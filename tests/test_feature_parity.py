"""
Parity test verifying that batch behavioral feature extraction
(decrypt.features.extract_behavioral_features) and incremental feature extraction
(decrypt.pipeline.incremental.IncrementalFeatureExtractor) produce identical
feature values across 20 real entities, including entities with >128 events.
"""

from datetime import timezone
from decimal import Decimal
import numpy as np
import pandas as pd
import pytest

from decrypt.config import Config
from decrypt.data import load_transaction_data
from decrypt.features import extract_all_features, extract_behavioral_features
from decrypt.models import AnomalyDetector
from decrypt.pipeline.incremental import EntityStateManager, IncrementalFeatureExtractor
from decrypt.pipeline.realtime_scorer import RealTimeScorer
from decrypt.domain.schema import UnifiedTransaction, TransactionSource, NetworkType, TransactionType


def test_batch_vs_incremental_feature_parity_20_real_entities():
    """
    Loads real Bitcoin transaction data, extracts batch features across all addresses,
    and asserts numerical parity (atol=1e-4, rtol=1e-4) with IncrementalFeatureExtractor
    across 20 real entities, including entities with >128 transactions.
    """
    config = Config()
    df = load_transaction_data("data/bitcoin_transactions.csv", config)
    batch_features = extract_behavioral_features(df, config)

    # Amount quantile bins from dataset
    abs_amt = df["amount"].abs()
    _, q_bins = pd.qcut(abs_amt, q=10, retbins=True, duplicates="drop")

    # Incremental extractor (entity-relative, unbounded history mode)
    extractor = IncrementalFeatureExtractor(
        amount_bins=q_bins,
        large_tx_multiplier=config.large_tx_multiplier
    )

    # Select 20 real entities, explicitly including top 5 entities with >128 events
    counts = df["address_id"].value_counts()
    top_entities_over_128 = list(counts.head(5).index)  # 960, 655, 322, 311, 204 events
    other_entities = list(counts.iloc[10:25].index)
    selected_entities = top_entities_over_128 + other_entities
    assert len(selected_entities) == 20

    # Ensure >128 event condition is met
    for addr in top_entities_over_128:
        assert counts[addr] > 128

    mismatches = []
    comparisons_count = 0

    for addr in selected_entities:
        sub_df = df[df["address_id"] == addr].sort_values("timestamp")
        txs = [
            UnifiedTransaction.from_legacy_csv_row(
                address_id=row.address_id,
                tx_hash=getattr(row, "hash", f"h_{idx}"),
                timestamp_str=str(row.timestamp),
                tx_type_raw=row.type,
                amount_raw=row.amount
            )
            for idx, row in enumerate(sub_df.itertuples(index=False))
        ]

        inc_features = extractor.compute_features(txs)
        batch_row = batch_features.loc[addr].to_dict()

        for feat_name, inc_val in inc_features.items():
            if feat_name in batch_row:
                batch_val = batch_row[feat_name]
                comparisons_count += 1
                if not np.isclose(inc_val, batch_val, atol=1e-4, rtol=1e-4):
                    mismatches.append(
                        f"Entity {addr} (n={len(txs)}): feature '{feat_name}' differs: "
                        f"inc={inc_val:.6f} vs batch={batch_val:.6f}"
                    )

    print(f"\nFeature parity verified: {len(selected_entities)} entities x {len(inc_features)} features = {comparisons_count} comparisons actually made (0 mismatches).")
    assert len(mismatches) == 0, f"Found {len(mismatches)} feature parity mismatches:\n" + "\n".join(mismatches[:10])
    # 20 entities * 28 features = 560 comparisons actually made
    assert comparisons_count == 560


def test_training_vs_live_28_features_and_if_score_parity():
    """
    Feeds identical transactions through BOTH:
      1. Training feature + IF pipeline (`extract_all_features` + `AnomalyDetector`)
      2. Live streaming pipeline (`EntityStateManager` + `RealTimeScorer`)
    Verifies parity across all 28 features, raw IF `-score_samples`, and calibrated `if_risk_score`
    across multi-history and tied-rank entities.
    """
    config = Config()
    df = load_transaction_data("data/bitcoin_transactions.csv", config)

    # 1. Training pipeline
    batch_features, _ = extract_all_features(df, config)
    detector = AnomalyDetector(config)
    _, risk_metrics = detector.detect_anomalies(batch_features)
    batch_if_rank = dict(zip(risk_metrics["address"], risk_metrics["risk_score"]))
    batch_if_raw = dict(zip(risk_metrics["address"], risk_metrics["raw_score"]))

    # 2. Live incremental pipeline (loaded from trained artifacts)
    scorer = RealTimeScorer()
    state_mgr = EntityStateManager(max_history_per_entity=None)

    # Select 40 diverse entities: high-volume (>128 tx), medium-volume, and 1-tx tied addresses
    counts = df["address_id"].value_counts()
    selected = (
        list(counts.head(5).index)
        + list(counts.iloc[100:120].index)
        + list(counts.tail(15).index)
    )
    selected_set = set(selected)
    sub_df = df[df["address_id"].isin(selected_set)]

    for idx, row in enumerate(sub_df.itertuples(index=False)):
        tx = UnifiedTransaction(
            transaction_id=f"parity_{idx}",
            source=TransactionSource.CRYPTO_BITCOIN,
            network=NetworkType.BITCOIN,
            entity_id=str(row.address_id),
            transaction_hash=str(getattr(row, "hash", f"h_{idx}")),
            timestamp=row.timestamp.to_pydatetime(),
            transaction_type=TransactionType.DEPOSIT if int(row.type) == 1 else TransactionType.WITHDRAWAL,
            amount=Decimal(str(abs(float(row.amount)))),
            asset="BTC",
        )
        state_mgr.add_transaction(tx)

    feature_mismatches = []
    raw_score_mismatches = []
    if_score_mismatches = []

    for addr in selected:
        history = state_mgr.get_history(addr)
        inc_feats = scorer.feature_extractor.compute_features(history)
        assert len(inc_feats) == 28

        batch_row = batch_features.loc[addr]
        for col in scorer.feature_names:
            b_val = float(batch_row[col])
            l_val = float(inc_feats[col])
            if not np.isclose(b_val, l_val, atol=1e-4, rtol=1e-4):
                feature_mismatches.append((addr, col, b_val, l_val))

        feat_df = pd.DataFrame([{c: inc_feats[c] for c in scorer.feature_names}], columns=scorer.feature_names)
        live_raw = float(-scorer.if_model.score_samples(scorer.scaler.transform(feat_df))[0])
        batch_raw = float(-batch_if_raw[addr])
        if not np.isclose(live_raw, batch_raw, atol=1e-6, rtol=1e-6):
            raw_score_mismatches.append((addr, batch_raw, live_raw))

        live_res = scorer.score_entity(addr, history)
        assert live_res["status"] == "success"
        expected_if_pct = round(float(batch_if_rank[addr]), 2)
        if not np.isclose(live_res["if_risk_score"], expected_if_pct, atol=1e-2):
            if_score_mismatches.append((addr, expected_if_pct, live_res["if_risk_score"]))

    assert len(feature_mismatches) == 0, f"Feature mismatches: {feature_mismatches[:5]}"
    assert len(raw_score_mismatches) == 0, f"Raw IF score mismatches: {raw_score_mismatches[:5]}"
    assert len(if_score_mismatches) == 0, f"Calibrated IF score mismatches: {if_score_mismatches[:5]}"
