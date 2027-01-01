import json
from decimal import Decimal
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from decrypt.config import Config
from decrypt.domain.schema import (
    UnifiedTransaction,
    TransactionSource,
    NetworkType,
    TransactionType,
    TransactionStatus
)
from decrypt.storage.database import Base
from decrypt.storage.repository import TransactionRepository
from decrypt.pipeline.incremental import EntityStateManager, IncrementalFeatureExtractor
from decrypt.pipeline.realtime_scorer import RealTimeScorer
from decrypt.features import extract_all_features
from decrypt.models import AnomalyDetector
from decrypt.sequence import SequenceAnomalyDetector


@pytest.fixture
def in_memory_repo():
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield TransactionRepository(session)
    session.close()


def test_idempotent_transaction_saving(in_memory_repo):
    """Verify that saving the exact same transaction twice returns False and does not duplicate."""
    tx = UnifiedTransaction(
        transaction_id="tx_idemp_01",
        source=TransactionSource.BANKING_PLAID,
        network=NetworkType.FIAT_BANKING,
        entity_id="user_alpha",
        transaction_hash="hash_alpha",
        timestamp=datetime.now(timezone.utc),
        transaction_type=TransactionType.DEPOSIT,
        amount=Decimal("500.00"),
        asset="USD"
    )
    # First save: newly inserted
    assert in_memory_repo.save_transaction(tx) is True
    # Second save: duplicate detected
    assert in_memory_repo.save_transaction(tx) is False

    txs = in_memory_repo.get_entity_transactions("user_alpha")
    assert len(txs) == 1
    assert txs[0].amount == Decimal("500.00")


def test_incremental_feature_extraction():
    """Verify that incremental feature calculation produces the expected 23 behavioral features."""
    now = datetime.now(timezone.utc)
    history = [
        UnifiedTransaction(
            transaction_id=f"tx_{i}",
            source=TransactionSource.CRYPTO_BITCOIN,
            network=NetworkType.BITCOIN,
            entity_id="addr_test",
            transaction_hash=f"h_{i}",
            timestamp=now + timedelta(hours=i),
            transaction_type=TransactionType.DEPOSIT if i % 2 == 0 else TransactionType.WITHDRAWAL,
            amount=Decimal("10.0"),
            asset="BTC"
        )
        for i in range(4)
    ]
    extractor = IncrementalFeatureExtractor()
    feats = extractor.compute_features(history)

    assert feats["total_transactions"] == 4.0
    assert feats["total_volume"] == 40.0
    assert feats["net_flow"] == 0.0  # +10 -10 +10 -10
    assert feats["pass_through_ratio"] == 1.0  # min(dep, wd)/max(dep, wd)
    assert feats["direction_switch_count"] == 3.0
    assert feats["alternation_rate"] == 1.0
    assert feats["max_alternating_run_length"] == 4.0
    assert "activity_centroid" in feats
    assert 0.0 <= feats["activity_centroid"] <= 1.0
    assert "days_since_first" not in feats
    assert "days_until_end" not in feats


def test_realtime_scorer_short_history_vs_full():
    """Verify scoring logic for entities with <3 events vs >=3 events."""
    scorer = RealTimeScorer()
    now = datetime.now(timezone.utc)

    # 1. Short history (<3 events)
    short_history = [
        UnifiedTransaction(
            transaction_id="tx_s1",
            source=TransactionSource.CRYPTO_BITCOIN,
            network=NetworkType.BITCOIN,
            entity_id="addr_short",
            transaction_hash="h1",
            timestamp=now,
            transaction_type=TransactionType.DEPOSIT,
            amount=Decimal("1.5"),
            asset="BTC"
        )
    ]
    res_short = scorer.score_entity("addr_short", short_history)
    assert res_short["insufficient_history"] is True
    assert res_short["transformer_surprise"] == 0.0
    assert "fewer than 3 transactions" in res_short["explanation"]

    # 2. History with >=3 events
    full_history = short_history + [
        UnifiedTransaction(
            transaction_id=f"tx_s{i}",
            source=TransactionSource.CRYPTO_BITCOIN,
            network=NetworkType.BITCOIN,
            entity_id="addr_short",
            transaction_hash=f"h{i}",
            timestamp=now + timedelta(minutes=i*10),
            transaction_type=TransactionType.WITHDRAWAL if i == 2 else TransactionType.DEPOSIT,
            amount=Decimal("1.45"),
            asset="BTC"
        )
        for i in [2, 3]
    ]
    res_full = scorer.score_entity("addr_short", full_history)
    assert res_full["insufficient_history"] is False
    assert 0.0 <= res_full["ensemble_risk_score"] <= 100.0
    assert len(res_full["top_features"]) > 0


def _fit_minimal_artifacts(tmp_path, epochs: int = 1):
    """Fits and persists minimal valid 28-feature IF + Transformer artifacts in tmp_path."""
    base_weekday = pd.Timestamp("2024-01-01T00:00:00Z")  # Monday
    base_weekend = pd.Timestamp("2024-01-06T00:00:00Z")  # Saturday
    rows = []
    irregular_mins = [0, 5, 180, 182, 400, 410, 720, 725]
    for addr_idx in range(12):
        n_tx = 5 + (addr_idx % 4)  # 5..8 events for count/interaction variance
        start_ts = base_weekend if addr_idx >= 6 else base_weekday
        for tx_idx in range(n_tx):
            ts = (
                start_ts + pd.Timedelta(minutes=irregular_mins[tx_idx])
                if addr_idx % 2 == 1
                else start_ts + pd.Timedelta(hours=addr_idx * 10 + tx_idx)
            )
            if addr_idx < 6:
                tx_type = 1 if tx_idx % 2 == 0 else -1
            else:
                tx_type = -1 if tx_idx == 0 else 1
            amt = float((tx_idx + 1) * (addr_idx + 1))
            if addr_idx == 0 and tx_idx == n_tx - 1:
                amt *= 10.0  # triggers large_transaction_ratio > 0
            if addr_idx == 3:
                amt = 25.0  # constant amount -> modal_amount_share = 1.0
            rows.append({
                "address_id": f"addr_{addr_idx}",
                "hash": f"h_{addr_idx}_{tx_idx}",
                "timestamp": ts,
                "amount": amt * (1.0 if tx_type == 1 else -1.0),
                "type": tx_type,
            })
    df = pd.DataFrame(rows)

    cfg = Config(epochs=epochs, seed=42)
    features, _ = extract_all_features(df, cfg)
    detector = AnomalyDetector(cfg)
    detector.detect_anomalies(features)
    detector.save_if_artifacts(tmp_path)

    seq_detector = SequenceAnomalyDetector(cfg)
    fit_res = seq_detector.fit(df, outdir=tmp_path)
    assert fit_res["trained"] is True
    tf_scores_df, _, _ = seq_detector.score_addresses(df)
    tf_scores_df.to_csv(tmp_path / "risk_scores.csv", index_label="address")
    return seq_detector


def test_realtime_scorer_loads_sequence_bins(tmp_path):
    """Verify RealTimeScorer loads fitted IF/scaler and amt_edges/dt_edges saved during training."""
    seq_detector = _fit_minimal_artifacts(tmp_path, epochs=1)

    scorer = RealTimeScorer(model_dir=tmp_path)
    assert scorer.if_model is not None
    assert scorer.scaler is not None
    assert len(scorer.feature_names) == 28
    assert len(scorer.if_reference_scores) > 0
    assert scorer.tf_model is not None
    assert len(scorer.amount_bins) == len(seq_detector.amt_edges)
    assert len(scorer.dt_bins) == len(seq_detector.dt_edges)
    assert np.allclose(scorer.amount_bins, seq_detector.amt_edges)
    assert np.allclose(scorer.dt_bins, seq_detector.dt_edges)


def test_realtime_scorer_fails_loudly_on_missing_bin_keys(tmp_path):
    """Verify RealTimeScorer raises when transformer_bins.json lacks amt_edges/dt_edges."""
    (tmp_path / "transformer_bins.json").write_text(
        json.dumps({"amount_bins": [1.0, 2.0], "dt_bins": [0.5, 1.0]}),
        encoding="utf-8",
    )
    with pytest.raises(KeyError, match="amt_edges"):
        RealTimeScorer(model_dir=tmp_path)


def test_realtime_scorer_fails_loudly_when_if_artifacts_missing_or_mismatched(tmp_path):
    """Verify missing or schema-mismatched IF artifacts raise a clear error instead of fallback."""
    _fit_minimal_artifacts(tmp_path, epochs=1)
    if_path = tmp_path / "if_artifacts.joblib"

    # 1. Missing IF artifact file
    if_path.unlink()
    with pytest.raises(FileNotFoundError, match="if_artifacts.joblib"):
        RealTimeScorer(model_dir=tmp_path)

    # 2. Schema-mismatched IF artifact (wrong feature list)
    import joblib
    _fit_minimal_artifacts(tmp_path, epochs=1)
    bundle = joblib.load(if_path)
    bundle["feature_names"] = bundle["feature_names"][:-1]
    joblib.dump(bundle, if_path)
    with pytest.raises(ValueError, match="Feature schema mismatch"):
        RealTimeScorer(model_dir=tmp_path)


def test_fitted_if_loaded_and_same_volume_different_behavior_diverges():
    """Verify trained IF/scaler is loaded and differentiates identical-volume wallets with distinct behavior."""
    scorer = RealTimeScorer()
    assert scorer.if_model is not None
    assert scorer.scaler is not None
    assert len(scorer.feature_names) == 28

    base = datetime(2013, 6, 1, 12, 0, tzinfo=timezone.utc)

    # Wallet A: steady uniform deposits every hour (total volume = 100.0 BTC)
    wallet_steady = [
        UnifiedTransaction(
            transaction_id=f"tx_sv_a_{i}",
            source=TransactionSource.CRYPTO_BITCOIN,
            network=NetworkType.BITCOIN,
            entity_id="wallet_same_vol_steady",
            transaction_hash=f"ha_{i}",
            timestamp=base + timedelta(hours=i),
            transaction_type=TransactionType.DEPOSIT,
            amount=Decimal("10.0"),
            asset="BTC",
        )
        for i in range(10)
    ]

    # Wallet B: identical 100.0 BTC total volume & 10 txs, but rapid alternating pass-through after dormancy
    offsets_minutes = [0, 500, 501, 502, 503, 504, 505, 506, 507, 540]
    amounts_b = ["10.0", "10.0", "10.0", "10.0", "10.0", "10.0", "10.0", "10.0", "10.0", "10.0"]
    types_b = [
        TransactionType.DEPOSIT if i % 2 == 0 else TransactionType.WITHDRAWAL
        for i in range(10)
    ]
    wallet_alt = [
        UnifiedTransaction(
            transaction_id=f"tx_sv_b_{i}",
            source=TransactionSource.CRYPTO_BITCOIN,
            network=NetworkType.BITCOIN,
            entity_id="wallet_same_vol_alt",
            transaction_hash=f"hb_{i}",
            timestamp=base + timedelta(minutes=offsets_minutes[i]),
            transaction_type=types_b[i],
            amount=Decimal(amounts_b[i]),
            asset="BTC",
        )
        for i in range(10)
    ]

    res_steady = scorer.score_entity("wallet_same_vol_steady", wallet_steady)
    res_alt = scorer.score_entity("wallet_same_vol_alt", wallet_alt)

    assert res_steady["status"] == "success"
    assert res_alt["status"] == "success"
    assert res_steady["if_risk_score"] != res_alt["if_risk_score"]
    assert all("z_score" in f for f in res_steady["top_features"])
    assert all("z_score" in f for f in res_alt["top_features"])
