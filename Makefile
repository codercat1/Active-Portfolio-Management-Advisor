.PHONY: data features baselines train run-rl explain ui test

data:
	python -m src.data.pull --cfg config/project.yaml
	python -m src.data.clean --cfg config/project.yaml

features:
	python -m src.features.build --cfg config/project.yaml

baselines:
	python -m src.backtest.run_baselines --cfg config/project.yaml

train:
	python -m src.rl.train --cfg config/project.yaml --policy config/policy_version.json

run-rl:
	python -m src.backtest.run_policy --cfg config/project.yaml --policy artifacts/policy.pt

explain:
	python -m src.xai.make_reasons --cfg config/project.yaml
	python -m src.llm.format_rationales --cfg config/project.yaml

ui:
	streamlit run src/ui/app.py -- --cfg config/project.yaml

test:
	pytest -q
