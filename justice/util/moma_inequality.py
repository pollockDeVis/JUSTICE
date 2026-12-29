"""Decile burden and Theil-L inequality for the MOMA paper figures."""

import numpy as np


def theil_l_components(consumption, population):
    """Split the Theil-L index of consumption per person into between and within regions.

    consumption has shape (region, decile, ...) and every decile holds one tenth of
    its region's people. population has shape (region,). Returns (between, within),
    each of shape consumption.shape[2:]. Their sum is the index over all groups.
    Follows Emmerling et al. (2024), https://doi.org/10.1016/j.crsus.2023.100008.
    """
    share = np.asarray(population, dtype=float) / np.sum(population)
    regional = consumption.mean(axis=1)
    mean = np.tensordot(share, regional, axes=1)
    between = np.tensordot(share, np.log(mean / regional), axes=1)
    within = np.tensordot(share, np.log(regional) - np.log(consumption).mean(axis=1), axes=1)
    return between, within


def moma_decile_burden(saved, groups=((0,), (1, 2, 3, 4, 5, 6, 7, 8), (9,))):
    """Abatement spending and net damages of income groups, in % of each group's own
    consumption before both.

    saved holds the arrays of data/moma_paper/deciles_1001.npz. groups lists the deciles
    (0 is the poorest) pooled into each group; the default is the poorest decile, the
    eight in the middle (2nd to 9th) and the richest. A macro region's decile is the sum of that decile over
    its model regions. Returns (abatement, damages), each of shape
    (policy, macro region, year, group).
    """
    base = saved["gross"][..., None] * saved["weights_shares"]
    spent = saved["abatement"][..., None] * saved["weights_abatement"]
    lost = (saved["damage"][..., None] * saved["weights_damage"]
            - saved["gain"][..., None] * saved["weights_gain"])
    members = saved["region_to_macro"]

    def pooled(values):
        macro = np.stack([values[:, members == i].sum(axis=1) for i in range(members.max() + 1)], axis=1)
        return np.stack([macro[..., list(group)].sum(axis=-1) for group in groups], axis=-1)

    income = pooled(base)
    return 100 * pooled(spent) / income, 100 * pooled(lost) / income


def moma_half_burden(saved):
    """Abatement spending and net damages of the poorer and richer half of world population,
    in % of each half's own consumption before both.

    All model region x decile groups are ranked by consumption per person before both, for
    each policy and year. The poorer half is the lowest groups that together hold half of
    the people; the group on the boundary is split in proportion. Returns (abatement,
    damages), each of shape (policy, year, half) with the poorer half first.
    """
    base = saved["gross"][..., None] * saved["weights_shares"]
    spent = saved["abatement"][..., None] * saved["weights_abatement"]
    lost = (saved["damage"][..., None] * saved["weights_damage"]
            - saved["gain"][..., None] * saved["weights_gain"])
    people = np.repeat(0.1 * saved["population"][..., None], base.shape[-1], axis=-1)

    n_policy, n_year = base.shape[0], base.shape[2]
    abatement = np.zeros((n_policy, n_year, 2))
    damages = np.zeros((n_policy, n_year, 2))
    for i in range(n_policy):
        for t in range(n_year):
            order = np.argsort((base[i, :, t] / people[:, t]).ravel())
            count = people[:, t].ravel()[order]
            poorer = np.clip((count.sum() / 2 - (np.cumsum(count) - count)) / count, 0, 1)
            income = base[i, :, t].ravel()[order]
            for out, amount in ((abatement, spent), (damages, lost)):
                values = amount[i, :, t].ravel()[order]
                for half, part in enumerate((poorer, 1 - poorer)):
                    out[i, t, half] = 100 * (part * values).sum() / (part * income).sum()
    return abatement, damages
