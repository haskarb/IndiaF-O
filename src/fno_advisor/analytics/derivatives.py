"""Derivatives and option-chain analytics: OI buildup, PCR, Max Pain, OI walls, IV regime."""

from __future__ import annotations

from collections import defaultdict

from fno_advisor.models import DerivativesSnapshot, IVRegime, OIBuildupType, OptionChain


def _compute_max_pain(strikes: list[float], ce_oi: dict[float, int], pe_oi: dict[float, int]) -> float:
    if not strikes:
        return 0.0
    best_strike = strikes[0]
    min_pain = float("inf")
    for candidate in strikes:
        call_payout = sum(max(candidate - k, 0.0) * ce_oi.get(k, 0) for k in strikes)
        put_payout = sum(max(k - candidate, 0.0) * pe_oi.get(k, 0) for k in strikes)
        total_pain = call_payout + put_payout
        if total_pain < min_pain:
            min_pain = total_pain
            best_strike = candidate
    return best_strike


def analyze_derivatives(
    chain: OptionChain,
    spot_change_pct: float,
    hv20: float,
    hv_rank: float,
) -> DerivativesSnapshot:
    """Compute PCR, Max Pain, Call/Put walls, ATM IV regime, and OI buildup classification."""
    ce_oi: dict[float, int] = defaultdict(int)
    pe_oi: dict[float, int] = defaultdict(int)
    ce_doi = 0
    pe_doi = 0
    ce_iv_by_strike: dict[float, float] = {}
    pe_iv_by_strike: dict[float, float] = {}

    for c in chain.contracts:
        if c.option_type == "CE":
            ce_oi[c.strike] += max(c.oi, 0)
            ce_doi += c.change_in_oi
            if c.iv > 0:
                ce_iv_by_strike[c.strike] = c.iv
        else:
            pe_oi[c.strike] += max(c.oi, 0)
            pe_doi += c.change_in_oi
            if c.iv > 0:
                pe_iv_by_strike[c.strike] = c.iv

    strikes = sorted(set(ce_oi.keys()) | set(pe_oi.keys()))
    total_ce_oi = sum(ce_oi.values())
    total_pe_oi = sum(pe_oi.values())
    pcr_oi = round(total_pe_oi / max(total_ce_oi, 1), 2)

    if ce_doi > 0:
        pcr_change_oi = round(pe_doi / ce_doi, 2)
    elif pe_doi > 0:
        pcr_change_oi = 2.0
    elif ce_doi < 0 and pe_doi < 0:
        pcr_change_oi = round(abs(pe_doi) / max(abs(ce_doi), 1), 2)
    else:
        pcr_change_oi = pcr_oi

    max_pain = _compute_max_pain(strikes, ce_oi, pe_oi)

    # OI walls: resistance above/at spot for CE, support below/at spot for PE
    above_strikes = [k for k in strikes if k >= chain.spot * 0.995]
    below_strikes = [k for k in strikes if k <= chain.spot * 1.005]
    call_wall = (
        max(above_strikes, key=lambda k: ce_oi.get(k, 0))
        if above_strikes
        else (max(strikes, key=lambda k: ce_oi.get(k, 0)) if strikes else chain.spot)
    )
    put_wall = (
        max(below_strikes, key=lambda k: pe_oi.get(k, 0))
        if below_strikes
        else (max(strikes, key=lambda k: pe_oi.get(k, 0)) if strikes else chain.spot)
    )

    # ATM IV
    atm_strike = min(strikes, key=lambda k: abs(k - chain.spot)) if strikes else chain.spot
    atm_ivs = [
        iv
        for iv in (ce_iv_by_strike.get(atm_strike), pe_iv_by_strike.get(atm_strike))
        if iv is not None and iv > 0
    ]
    if atm_ivs:
        atm_iv = sum(atm_ivs) / len(atm_ivs)
    else:
        all_ivs = list(ce_iv_by_strike.values()) + list(pe_iv_by_strike.values())
        atm_iv = (sum(all_ivs) / len(all_ivs)) if all_ivs else max(hv20, 0.15)

    iv_hv_ratio = atm_iv / max(hv20, 0.05)
    if iv_hv_ratio >= 1.15 or (hv_rank >= 70.0 and iv_hv_ratio >= 1.0):
        iv_regime: IVRegime = "High"
    elif iv_hv_ratio <= 0.90 and hv_rank <= 35.0:
        iv_regime = "Low"
    else:
        iv_regime = "Normal"

    # OI change % (prefer futures OI change when available; else aggregate option OI change %)
    if chain.futures_oi_change_pct is not None:
        oi_change_pct = float(chain.futures_oi_change_pct)
    else:
        total_oi = total_ce_oi + total_pe_oi
        total_doi = ce_doi + pe_doi
        prev_oi = max(total_oi - total_doi, 1)
        oi_change_pct = (total_doi / prev_oi) * 100.0

    if spot_change_pct > 0.25 and oi_change_pct > 1.0:
        oi_buildup: OIBuildupType = "Long Buildup"
    elif spot_change_pct > 0.25 and oi_change_pct < -1.0:
        oi_buildup = "Short Covering"
    elif spot_change_pct < -0.25 and oi_change_pct > 1.0:
        oi_buildup = "Short Buildup"
    elif spot_change_pct < -0.25 and oi_change_pct < -1.0:
        oi_buildup = "Long Unwinding"
    else:
        oi_buildup = "Neutral"

    futures_basis_pct = 0.0
    if chain.futures_price is not None and chain.spot > 0:
        futures_basis_pct = ((chain.futures_price - chain.spot) / chain.spot) * 100.0

    return DerivativesSnapshot(
        oi_buildup=oi_buildup,
        oi_change_pct=round(oi_change_pct, 2),
        pcr_oi=pcr_oi,
        pcr_change_oi=pcr_change_oi,
        max_pain=round(max_pain, 2),
        call_wall=round(call_wall, 2),
        put_wall=round(put_wall, 2),
        atm_iv=round(atm_iv, 4),
        iv_hv_ratio=round(iv_hv_ratio, 2),
        iv_regime=iv_regime,
        futures_basis_pct=round(futures_basis_pct, 2),
        source=chain.source,
    )
