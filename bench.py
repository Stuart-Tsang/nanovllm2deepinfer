import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams
# from vllm import LLM, SamplingParams

# 构造256条随机请求，测量处理完它们需要多久，并计算输出token的吞吐量
def main():
    seed(0)
    num_seqs = 256
    max_input_len = 1024    # 每条请求的输入最多为1024个token
    max_output_len = 1024    # 每条请求的输出最多为1024个token

    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    llm = LLM(path, enforce_eager=False, max_model_len=4096) # max_model_len设置单条序列支持的最大总长度，包含输入和生成内容

    # 生成256条输入，每条输入长度随机，范围为100-1024
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    # 创建256份参数，和前面的256条输入一一对应
    # 忽略EOS使得不因为生成EOS提前停止，让实验参数控制控制输出长度
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_output_len)) for _ in range(num_seqs)]
    # uncomment the following line for vllm
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    # 预热完整生成流程: 先处理一个短文本请求，返回结果直接丢弃
    llm.generate(["Benchmark: "], SamplingParams())
    llm.step_records.clear()
    llm.request_records.clear()
    
    # 正式运行笔记时
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)

    r = next(r for r in llm.step_records if not r.is_prefill)
    print(r)
    print(f"GPU span / wall: {r.gpu_busy:.1%}")

    records = llm.request_records
    assert len(records) == num_seqs
    assert len({r.seq_id for r in records}) == num_seqs
    assert sum(len(s.finished) for s in llm.step_records) == num_seqs

    for r in records:
        assert len(r.token_times) == r.num_output_tokens
        assert r.ttft >= 0
        assert all(dt >= 0 for dt in r.tbt)

    step_preemptions = sum(len(s.preempted) for s in llm.step_records)
    request_preemptions = sum(r.num_preemptions for r in records)
    assert step_preemptions == request_preemptions

    print(f"记录检查通过：{len(records)} 个请求，{step_preemptions} 次抢占")
    print(f"最大 TTFT：{max(r.ttft for r in records):.3f}s")

    # 遍历所有请求的参数，把每个请求设定的输出token数量相加，将结果作为总输出token数量
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    # 分子只算了输出token，而分母包含了处理输入的时间，
    # 所以输入变长，即使输出量相同，吞吐量也可能下降。
    throughput = total_tokens / t   
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")


if __name__ == "__main__":
    main()
