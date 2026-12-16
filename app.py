import importlib.util
import os
import sys
import warnings

# Suppress deprecated engine notices in console output
warnings.filterwarnings("ignore", message=".*Eventlet.*")
warnings.filterwarnings("ignore", message=".*google\\.generativeai.*")

# Ensure project root stays ahead of web_ui on sys.path so `web_ui.app` resolves predictably
project_root = os.path.dirname(os.path.abspath(__file__))
web_ui_dir = os.path.join(project_root, "web_ui")
if project_root not in sys.path:
    sys.path.insert(0, project_root)
if web_ui_dir not in sys.path:
    sys.path.append(web_ui_dir)


def _load_web_ui_app():
    """Load `web_ui/app.py` safely even if a stray directory or namespace shadows `web_ui.app`."""
    import_exc = None
    try:
        import web_ui  # noqa: F401
        import web_ui.app as web_app
    except Exception as exc:
        import_exc = exc
        web_app = None

    if web_app is not None and hasattr(web_app, "app") and hasattr(web_app, "socketio"):
        return web_app

    resolved_file = getattr(web_app, "__file__", None) if web_app is not None else None
    resolved_path = getattr(web_app, "__path__", None) if web_app is not None else None
    print(
        f"[app.py] WARNING: 'web_ui.app' resolved without .app "
        f"(exc={import_exc!r}, file={resolved_file!r}, path={resolved_path!r}); loading explicit web_ui/app.py",
        file=sys.stderr,
        flush=True,
    )

    web_ui_app_path = os.path.join(web_ui_dir, "app.py")
    if not os.path.isfile(web_ui_app_path):
        listing = sorted(os.listdir(web_ui_dir)) if os.path.isdir(web_ui_dir) else "<missing dir>"
        raise RuntimeError(f"Missing {web_ui_app_path}; web_ui listing={listing}")

    spec = importlib.util.spec_from_file_location("web_ui.app", web_ui_app_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {web_ui_app_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["web_ui.app"] = mod
    if "web_ui" in sys.modules:
        try:
            setattr(sys.modules["web_ui"], "app", mod)
        except Exception:
            pass
    spec.loader.exec_module(mod)

    if not hasattr(mod, "app") or not hasattr(mod, "socketio"):
        size = os.path.getsize(web_ui_app_path)
        listing = sorted(os.listdir(web_ui_dir)) if os.path.isdir(web_ui_dir) else "<missing dir>"
        raise RuntimeError(
            f"Loaded {web_ui_app_path} (size={size}B) without app/socketio attributes; listing={listing}"
        )
    return mod


web_app = _load_web_ui_app()
app = web_app.app
socketio = web_app.socketio

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    socketio.run(app, host="0.0.0.0", port=port, debug=False)
