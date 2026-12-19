"""onprem.ai: installs ablernie.py (refusal-direction work) in every Python process of the container.

On PYTHONPATH ahead of the image's own /usr/lib/python3.12/sitecustomize.py, which is run first
so that nothing of the image changes. Nothing is installed unless ABL_OVERLAY,
ABL_BAKE_DIRECTIONS or ABL_RUNTIME=1 is set:

- the weight stream of the target model (Ernie5_5ForCausalLM) and of the DSpark drafter
  (Ernie5_5DSparkForCausalLM) passes through ablernie.overlay_weights / bake_weights;
- with ABL_RUNTIME=1, ablernie.attach_runner hooks the loaded models in each GPU worker, and
  the API server's FastAPI app gets the /abl routes.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

_IMAGE_SITECUSTOMIZE = "/usr/lib/python3.12/sitecustomize.py"
if os.path.isfile(_IMAGE_SITECUSTOMIZE) and os.path.realpath(_IMAGE_SITECUSTOMIZE) != os.path.realpath(__file__):
    try:
        _spec = importlib.util.spec_from_file_location("_image_sitecustomize", _IMAGE_SITECUSTOMIZE)
        _spec.loader.exec_module(importlib.util.module_from_spec(_spec))
    except Exception:
        pass

_RUNTIME = os.environ.get("ABL_RUNTIME") == "1"
_WEIGHTS = bool(os.environ.get("ABL_OVERLAY") or os.environ.get("ABL_BAKE_DIRECTIONS"))


def _wrap_load_weights(cls, kind):
    original = cls.__dict__["load_weights"]

    def load_weights(self, weights, *args, **kwargs):
        import ablernie
        if os.environ.get("ABL_BAKE_DIRECTIONS"):
            weights = ablernie.bake_weights(weights, kind)
        if os.environ.get("ABL_OVERLAY"):
            weights = ablernie.overlay_weights(weights, kind)
        return original(self, weights, *args, **kwargs)
    cls.load_weights = load_weights


def _wrap_runner(cls):
    original = cls.__dict__["load_model"]

    def load_model(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        import ablernie
        try:
            ablernie.attach_runner(self)
        except Exception as e:  # report, never kill serving
            ablernie.RUNTIME.errors.append("attach: %s: %s" % (type(e).__name__, e))
            import traceback
            traceback.print_exc()
        return out
    cls.load_model = load_model


def _wrap_fastapi(cls):
    original = cls.__init__

    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        import ablernie
        ablernie.add_routes(self)
    cls.__init__ = __init__


class _Loader(importlib.abc.Loader):
    def __init__(self, original, patch):
        self.original = original
        self.patch = patch

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        self.patch(module)


_PATCHES = {}
if _WEIGHTS:
    _PATCHES["vllm_ernie.models.ernie5_5.nvidia.model"] = lambda m: _wrap_load_weights(m.Ernie5_5ForCausalLM, "layers")
    _PATCHES["vllm_ernie.models.ernie5_5.nvidia.dspark"] = lambda m: _wrap_load_weights(m.Ernie5_5DSparkForCausalLM, "mtp")
if _RUNTIME:
    _PATCHES["vllm.v1.worker.gpu_model_runner"] = lambda m: _wrap_runner(m.GPUModelRunner)
    # the "V2" runner, where a build selects it; a class is wrapped against its own method
    _PATCHES["vllm.v1.worker.gpu.model_runner"] = (
        lambda m: _wrap_runner(m.GPUModelRunner) if "load_model" in getattr(getattr(m, "GPUModelRunner", None), "__dict__", {}) else None)
    _PATCHES["fastapi.applications"] = lambda m: _wrap_fastapi(m.FastAPI)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        patch = _PATCHES.get(fullname)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, patch)
        return spec


if _PATCHES:
    sys.meta_path.insert(0, _Finder())
