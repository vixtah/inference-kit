import runpy
import sys
from pathlib import Path
from types import ModuleType

WORKER = Path(__file__).parents[1] / "inference_kit" / "mlx_decide_worker.py"


def test_the_gpu_buffer_cache_is_limited_before_the_model_loads(monkeypatch):
    """Without a limit MLX keeps nearly every buffer it ever freed."""
    calls = []
    core, mlx, mlx_lm = ModuleType("mlx.core"), ModuleType("mlx"), ModuleType("mlx_lm")
    core.set_cache_limit = lambda limit: calls.append(("limit", limit))
    mlx.core = core

    def load(model):
        calls.append(("load", model))
        raise RuntimeError("no model in tests")

    mlx_lm.load = load
    for module in (mlx, core, mlx_lm):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys, "argv", ["worker", "some-model"])

    runpy.run_path(str(WORKER), run_name="__main__")

    assert calls == [("limit", 1 << 30), ("load", "some-model")]
