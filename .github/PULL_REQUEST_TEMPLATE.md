## Summary

Describe the problem and the resulting behavior.

## Type

- [ ] Bug fix
- [ ] New feature
- [ ] Refactor (no functional changes)
- [ ] Tests
- [ ] Documentation
- [ ] CI / Infrastructure
- [ ] Tooling / Dependencies
- [ ] Other (explain in Summary)

## Scope

- [ ] Data ingestion, schema, or dataset splits
- [ ] Preprocessing or feature engineering
- [ ] Model training
- [ ] Evaluation or metrics
- [ ] Inference or pipeline orchestration
- [ ] Tests
- [ ] CI / CD / configuration
- [ ] Tooling / Dependencies
- [ ] Documentation

## Changes

-

## Validation

List the checks run and their results. State explicitly if something was not tested.

## ML impact

For changes to data, preprocessing, training, or evaluation, describe dataset/version,
split strategy, leakage prevention, random seeds, and metric changes. Write N/A otherwise.
Dataset version: `b2t25 data-v1` unless the change rebuilds `datasets/b2t25`. Split
protocol: `split_standard` or `split_chronological`.
Do not include private datasets or sensitive records.

## Checklist

- [ ] Tests cover the behavior changed, where applicable.
- [ ] CI passes, including formatting, lint, coverage, and package installation.
- [ ] Documentation and `uv.lock` are updated where needed.
- [ ] No secrets, private data, trained models, or generated outputs are committed.
- [ ] Breaking changes and reproducibility impacts are described above.
