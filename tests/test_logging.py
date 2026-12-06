import logging

from lbmtorch import BGK, D2Q9, Simulation
from lbmtorch import simulation as simulation_module


def test_run_logs_progress_and_summary(caplog, monkeypatch):
    monkeypatch.setattr(simulation_module, "LOG_INTERVAL_S", 0.0)
    monkeypatch.setattr(simulation_module._Progress, "SYNC_EVERY", 1)
    sim = Simulation(D2Q9, BGK(tau=0.8), (8, 8))
    with caplog.at_level(logging.INFO, logger="lbmtorch.simulation"):
        sim.run(4)
    assert "step 2/4 ( 50%)" in caplog.text and "eta" in caplog.text
    assert "run done: 4 steps" in caplog.text


def test_short_run_quiet(caplog):
    with caplog.at_level(logging.INFO, logger="lbmtorch.simulation"):
        Simulation(D2Q9, BGK(tau=0.8), (8, 8)).run(3)
    assert caplog.text == ""


def test_run_silent_by_default(caplog):
    Simulation(D2Q9, BGK(tau=0.8), (8, 8)).run(3)
    assert caplog.text == ""
