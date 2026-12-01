"""Build the vLLM engine config from the real checkpoint WITHOUT loading weights
(no GPU memory needed): validates flags, quant detection, KV dtype, sampling."""
import sys
from vllm.entrypoints.common.cli_args import make_arg_parser
try:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
except ImportError:
    from vllm.utils import FlexibleArgumentParser
from vllm.engine.arg_utils import AsyncEngineArgs
p = make_arg_parser(FlexibleArgumentParser())
ns = p.parse_args(sys.argv[1:])
if getattr(ns, "model_tag", None): ns.model = ns.model_tag
ea = AsyncEngineArgs.from_cli_args(ns)
cfg = ea.create_engine_config()
mc, cc, sc = cfg.model_config, cfg.cache_config, cfg.scheduler_config
print("arch", mc.architectures, "quant", mc.quantization, "dtype", mc.dtype, "max_len", mc.max_model_len)
print("kv", cc.cache_dtype, "prefix", cc.enable_prefix_caching)
print("sched max_num_seqs", sc.max_num_seqs, "batched", sc.max_num_batched_tokens, "async", sc.async_scheduling, "chunked", sc.enable_chunked_prefill)
print("moe_backend", cfg.kernel_config.moe_backend, "perf", getattr(cfg, "performance_mode", None) or getattr(cfg.compilation_config, "mode", None))
print("gen override", mc.override_generation_config, "gen cfg", mc.generation_config)
print("diff sampling", mc.get_diff_sampling_param())
print("cudagraph sizes max", cfg.compilation_config.max_cudagraph_capture_size)
print("reasoning", ns.reasoning_parser, "served", ns.served_model_name)
sc2 = cfg.speculative_config
print("spec", None if sc2 is None else {k: getattr(sc2, k, None) for k in ("method", "num_speculative_tokens", "model", "prompt_lookup_min", "prompt_lookup_max")},
      "draft vocab", None if sc2 is None or sc2.draft_model_config is None else sc2.draft_model_config.get_vocab_size())
