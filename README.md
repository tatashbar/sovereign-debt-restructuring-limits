# The limits of sovereign debt restructuring and optimal borrowing under repeated shocks

Tohid Atashbar. Version v1.0, 6 December 2026. Not yet peer reviewed.

Archived on Zenodo: https://doi.org/10.5281/zenodo.24879988 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.24879989 .

## What this is

A paper (`paper/sovereign_debt_limits.pdf`, 24 pages, with its LaTeX source), the programs that check its
examples and formulas (`code/`) and their saved outputs (`outputs/`).

## The question

A sovereign offers its creditors a restructuring that is paid from a dated fiscal budget. The creditors discount
the future at different rates. Each creditor's claim, valued alone, fits inside the budget. Can a voluntary
agreement with all of them still be impossible? And what does that mean for how much the sovereign should borrow
in the first place, when further shocks can follow?

## What is in the paper

- The set of recoveries that all creditors can accept at once depends on the timing of the budget, not only on
  its present values. For two creditor classes the comparison of two budgets with the same present values is
  exact: one set contains the other if and only if a positive-part transform of the budget is ordered, which is
  the convex order (Theorem 1). The present values at fewer discount factors than dates do not identify the set.
- If two different budgets have the same present value at three distinct discount factors, then for every pair
  of creditors neither budget's set contains the other's. Some claims become infeasible and others feasible
  with no change in any single present value (Corollary 1).
- How much liquid funding a patient creditor needs to buy out the others and remove the timing constraint, and
  when no amount is enough (Proposition 1).
- Financing ceilings when creditors must accept again after each shock, on any finite shock tree. The ceiling
  is lowest when every creditor renews acceptance, higher when one does, and highest under commitment at the
  start (Theorem 2). In the worked example the three ceilings are 6/5, 9/7 and 4/3, and the test on separate
  present values gives 3/2.
- An issuance and settlement model with stated payoffs from rejection. Lower borrowing can maximize welfare,
  under collective and under independent enforcement, with a threshold for the cost of disruption (Theorem 3,
  Proposition 2). The example is strict and holds on an open set of parameters.
- Liquidity reserves, a finite diagnostic for joint feasibility with the smallest fiscal repair, and two
  appendices: a certificate on a scenario tree, and coupon limits as a benchmark.

## What is known and is used as such

- The description of the joint feasible set. It is the individual pieces set of the fair-division literature:
  Dubins and Spanier (1961), Barbanel (2005). The paper starts from it and does not claim it.
- The convex order and lift zonoids (Shaked and Shanthikumar 2007, Koshevoy and Mosler 1998),
  linear-programming duality, natural debt limits, and the wedge between sequential and pooled constraints
  from the literature on limited commitment.
- Bargaining with creditors of different patience: Ghosal and Miller (2015). Their object is a bargaining
  mechanism with early and late exchanges, not the division of a fixed dated budget.
- We did not find an earlier statement of the ordering of acceptance frontiers in Theorem 1, of Corollary 1, of the
  ceilings of Theorem 2 or of Proposition 1.

## Limits

- The paper is theoretical. Every example is constructed. No country data and no calibration are used.
- The results are conditional on linear creditor valuations with constant discount factors, a given fiscal
  envelope, stated rejection rights, restricted transfers between creditors and the stated funding and
  bargaining protocols. Section 3.4 shows how far liquid trading between creditors removes the restriction.
- The welfare results are shown in a constructed example and on an open set of parameters around it, not in
  general. The paper does not say that more shocks always lower the best issue.
- The diagnostic is not a comparability-of-treatment test and not a debt sustainability analysis.
- The computations supplement the proofs. They say nothing about empirical relevance.

## How to check

Python with `numpy` and `scipy` (`code/requirements.txt` gives the versions of the first run). No network access
is needed. From inside `code/`:

```
python verify_joint_timing_frontiers.py
python verify_extensions.py
python diagnostic.py example_input.json
python independent_checks.py
```

- `verify_joint_timing_frontiers.py`: the examples of Sections 3 and 4 in exact fractions, the issuance ceiling
  against direct linear programs, the three commitment regimes, and random budgets that match three to six
  present values.
- `verify_extensions.py`: the welfare values and thresholds of Section 5 in exact fractions, and comparisons
  with direct linear programs for the settlement costs, the liquidity of Proposition 1, the diagnostic, the
  reserve frontier and random shock trees.
- `diagnostic.py`: the diagnostic of Section 7 for a given budget, discount factors and reservation values.
- `independent_checks.py`: six further checks written separately, among them Theorem 1(i) by direct linear
  programs on 294 pairs of budgets.

`outputs/first_run/` and `outputs/second_run/` hold the saved outputs of two separate runs (Python 3.13.5 with
numpy 2.3.5 and scipy 1.17.0; Python 3.11 with numpy 2.4.2 and scipy 1.17.1). They agree except in the last
digits of two reported rounding errors. To rebuild the paper: `pdflatex sovereign_debt_limits.tex`, three times,
in `paper/` (needs `pgfplots`).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.2 (OpenAI) and Claude Fable 5.2
(Anthropic), inside his own AI modeling tool, Economic Modeling Studio ("The Studio"),
https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance;
see the section of that name in the paper. The author is responsible for the content and for any errors.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive
Board, or IMF management.

## Licence

Paper, saved outputs and text: CC BY 4.0. Programs: MIT License. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The limits of sovereign debt restructuring and optimal borrowing under repeated shocks.* Version 1.0, 6 December 2026. https://doi.org/10.5281/zenodo.24879988 (all versions); https://github.com/tatashbar/sovereign-debt-restructuring-limits.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
