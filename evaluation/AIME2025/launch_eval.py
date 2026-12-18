"""Configure and launch the native EvalScope task; no local evaluation logic."""
from evalscope import run_task
from evalscope.api.metric.semantics import MetricSelector
from evalscope.arguments import parse_args
from evalscope.config import parse_task_config


def main():
    config = parse_task_config(parse_args())
    dataset = config.dataset_args.setdefault('aime25', {})
    # Native pass@k emits several metrics; declare mean accuracy as the headline.
    selector = dataset.get('primary_metric', {'name': 'accuracy', 'aggregation': 'mean'})
    if isinstance(selector, dict):
        selector = MetricSelector.model_validate(selector)
    dataset['primary_metric'] = selector
    run_task(config)


if __name__ == '__main__':
    main()
