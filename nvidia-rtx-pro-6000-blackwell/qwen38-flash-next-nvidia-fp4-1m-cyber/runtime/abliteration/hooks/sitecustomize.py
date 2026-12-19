import os

if os.environ.get("ABL_HOOKS") == "1":
    try:
        import abl_hooks

        abl_hooks.patch()
    except Exception as e:  # report, never crash the boot
        try:
            from pathlib import Path

            with open(Path(os.environ.get("ABL_OUT", "/out"), "HOOK_ERROR"), "a") as fh:
                fh.write(f"sitecustomize: {type(e).__name__}: {e}\n")
        except Exception:
            pass
