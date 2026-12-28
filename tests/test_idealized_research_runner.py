import numpy as np
import pytest

from scripts.run_idealized_backtest import performance, sensitivity


def test_initial_loss_counts_as_drawdown_and_cash_days_remain_in_sample():
    result = performance(np.array([-.10, 0., .10]))
    assert result["observations"] == 3
    assert result["cumulative_return"] == pytest.approx(-.01)
    assert result["max_drawdown"] == pytest.approx(-.10)


def test_missing_position_sensitivity_preserves_observed_days_and_weights():
    # A 10% adverse outcome on 4% missing gross exposure costs 40bps.
    # Gross exposure already includes both long and short absolute weights.
    base = np.array([.01, -.02, 0.])
    gross = np.array([.04, 0., .02])
    metrics, paths = sensitivity(base, gross)
    assert np.allclose(paths.adverse_10pct, [.006, -.02, -.002])
    assert np.allclose(paths.favorable_10pct, [.014, -.02, .002])
    assert np.array_equal(paths.zero_return_base, base)
    assert metrics.loc[metrics.scenario.eq("zero_return_base"), "cumulative_return"].iloc[0] == pytest.approx(.9898 - 1)


@pytest.mark.parametrize("returns", [[np.nan], [-1.], [-1.1]])
def test_incomplete_or_ruined_portfolios_are_not_reported_as_normal_performance(returns):
    with pytest.raises(ValueError):
        performance(np.array(returns))


def test_runner_refuses_to_overwrite_archived_results_before_loading_inputs(tmp_path):
    import json
    from scripts.run_idealized_backtest import run
    output = tmp_path / 'existing'
    output.mkdir()
    marker = output / 'summary.json'
    marker.write_text('{"archived": true}')
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'input_dir': str(tmp_path / 'absent_inputs'),
        'out_dir': str(output), 'reports_dir': str(tmp_path / 'report'),
        'simulation_mode': 'idealized', 'missing_price_policy': 'zero_return',
        'transaction_cost_bps': 0, 'slippage_bps': 0}))
    with pytest.raises(ValueError, match='Refusing to overwrite'):
        run(config)
    assert marker.read_text() == '{"archived": true}'
