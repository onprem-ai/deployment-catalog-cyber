"""onprem.ai: installs ablqwen4.py (refusal-direction work) in every Python process of the container.

On PYTHONPATH; an image's own sitecustomize.py, if there is one further down sys.path, is run
first so that nothing of the image changes. Nothing is installed unless ABL_OVERLAY,
ABL_BAKE_DIRECTIONS or ABL_RUNTIME=1 is set:

- the weight streams of the target model (Qwen4ExpForConditionalGeneration) and of the MTP model
  (Qwen4ExpForCausalLMMTP) pass through ablqwen4.bake_weights / overlay_weights;
- with ABL_RUNTIME=1, each model is hooked once it has loaded its weights (ablqwen4.RUNTIME),
  and SGLang's FastAPI app gets the /abl routes.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

_here = os.path.dirname(os.path.realpath(__file__))
for _dir in sys.path:
    _cand = os.path.join(_dir or ".", "sitecustomize.py")
    if os.path.isfile(_cand) and os.path.dirname(os.path.realpath(_cand)) != _here:
        try:
            _spec = importlib.util.spec_from_file_location("_image_sitecustomize", _cand)
            _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
        except Exception:
            pass
        break

_RUNTIME = os.environ.get("ABL_RUNTIME") == "1"
_WEIGHTS = bool(os.environ.get("ABL_OVERLAY") or os.environ.get("ABL_BAKE_DIRECTIONS"))

MODELS = {
    "sglang.srt.models.qwen4_exp": ("Qwen4ExpForConditionalGeneration", "target"),
    "sglang.srt.models.qwen4_exp_mtp": ("Qwen4ExpForCausalLMMTP", "mtp"),
}


def _wrap(cls, kind):
    original = getattr(cls, "load_weights")   # the MTP class inherits it

    def load_weights(self, weights, *args, **kwargs):
        import ablqwen4
        if os.environ.get("ABL_BAKE_DIRECTIONS"):
            weights = ablqwen4.bake_weights(weights, kind)
        if os.environ.get("ABL_OVERLAY"):
            weights = ablqwen4.overlay_weights(weights, kind)
        out = original(self, weights, *args, **kwargs)
        if _RUNTIME:
            try:
                ablqwen4.RUNTIME.attach(self, kind == "mtp")
            except Exception as e:  # report, never kill serving
                ablqwen4.RUNTIME.errors.append("attach: %s: %s" % (type(e).__name__, e))
                import traceback
                traceback.print_exc()
        return out
    cls.load_weights = load_weights


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        if module.__name__ == "sglang.srt.entrypoints.http_server":
            import ablqwen4
            ablqwen4.add_routes(module)
            return
        cls_name, kind = MODELS[module.__name__]
        _wrap(getattr(module, cls_name), kind)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, names):
        self.names = names

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.names:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader)
        return spec


_names = set()
if _WEIGHTS or _RUNTIME:
    _names |= set(MODELS)
if _RUNTIME:
    _names.add("sglang.srt.entrypoints.http_server")
if _names:
    sys.meta_path.insert(0, _Finder(_names))
