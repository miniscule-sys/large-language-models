# Model Collections  

Contains popular LLM model core architectures and techniques in *Google_Colab* notebook format for quick testing with raw data.  


## 🚀 Features  
* **Mistral-style Sparse MoE** Core: Custom deterministic token routing logic mapping tokens to top- $k$ expert sub-networks to increase model capacity without proportional compute costs.
* **Dropless Routing** for MoE: It processes every single token. If an expert is assigned 10x more tokens than others, the model calculates all of them. This ensures no information loss and makes it run faster in GPU based training.  
* **RoPE** and **YaRN** scaling to improve long-context coherence and scaling.  
* **QK Norm** (non-MLA): Modern layer normalization applied globally for stabilizer scale-invariance during high-throughput training runs.  
* Hyperparameter Scaling Configuration: Integrated tuning layout designed to quickly experiment with model sizes, expert counts, and optimization boundaries.  
* MLA with weight absorption (DeepSeek-V2).  
* Deep-Network Residual Scaling Initialization, to avoid model drifting during scaling.  
* *min-p* and *temp* scaling for autoregressive decoding.  
* Can be trained and used in both **Windows** and **Linux** based environments, bypassing certain FlashAttention and Linux ONLY requirement bottlenecks.  
* Kimi's **Delta Attention** with chunkwise parallelized formulation 
* **Grouped-Query-Attention** with Sliding window and Attention Sink. 


## Models  

### MixGPT  

This MHA-MoE fusion variant implements a Decoder Transformer with a sparse top- $k$ gating routing layer over multiple Feed-Forward Network (FFN) blocks, which uses *SwiGLU* activation.  

It has Dense FeedForward Network too, which can use either *SwiGLU* or *GELU* activations.  

__🏗️ Architecture Design__  

```
[Token Input] -> [Embedding + RoPE] -> [Multi-Head Attention] -> [MoE Gate Router]
                                                                        |
                                                 --------------------------------
                                                |               |                |
                                            [Expert 1]      [Expert 2]   ... [Expert N]
                                                |               |                |
                                                 --------------------------------
                                                                |
                                                           [RMSNorm] -> [Token Prediction Output]
```  


The model integrates RoPE and YaRN scaling. So if `scale_factor` is 1, it uses RoPE, otherwise YaRN scaling.  
During inference, you can adjust `new_scale_factor` to get higher context length range.  

```python
    new_scale_factor:int = 0  # Adjust this if you want to extend context further during generation
    final_scale_factor = og_scale_factor + new_scale_factor
``` 
____________________  

### MimiKoKo-M1 (DeepSeek's MLA)  

DeepSeek-V2 MLA architecture for Single GPU usage. It can use either Dense or MoE as FFN. This architecture can use a mixture of MoE and non-MoE FFN, just like the original DS-V2.  

**M1.0**: MLA + standard sparse MoE (Hybrid FFN) + RoPE  
**M1.1**: M-1.0 + RoPE/YaRN  
**M1.2**: MLA + SparseMoE with shared exp + standard sparse MoE (Hybrid FFN) + RoPE/YaRN  


__🏗️ Architecture Design__  
 

__Attention Topology__  

![alt text](assets/image.png)  


__Model Topology__  

```text
[Input Tokens]
       │
   [Embedding]
       │
 ┌─────┴──────────────────────────────────┐
 │  Transformer Decoder Layer (x Layers)  │
 │                                        │
 │  ┌───────────[ RMSNorm ]────────────┐  │
 │  │                                  │  │
 │  │   Multi-Head Latent Attention   │  │
 │  │   - Low-Rank Compression        │  │
 │  │   - Weight Absorption Matrix    │  │
 │  └──────────────────────────────────┘  │
 │                  │                     │
 │            (Residual Add)              │
 │                  │                     │
 │  ┌───────────[ RMSNorm ]────────────┐  │
 │  │                                  │  │
 │  │     MoE Block / SwiGLU FFN       │  │
 │  │     - Top-K Expert Router        │  │
 │  │     - Token Indexing (No Pad)    │  │
 │  └──────────────────────────────────┘  │
 │                  │                     │
 │            (Residual Add)              │
 └──────────────────┬─────────────────────┘
                    │
              [ Final Norm ]
                    │
               [ LM Head ] ──> [ Output Logits ]
```  


![alt text](assets/Architecture_dia_M1+M2.png)  

____________________  

### MimiKoKo-D1 (Kimi Delta Attention)  

This model contains a cross-platform compatible implementaion of Kimi's DeltaNet Linear Attention architecture (KDA) architecture with a Dense FF network.  

* Platform Portability (No Triton Required): Running entirely on native PyTorch operations (einsum, solve_triangular, cumsum), the model can run on any hardware, making it a universal reference.  
* Improved Matrix Conditioning: In the chunkwise function, the scalar $\beta$ was factored out of the initial intermediate tensors ($U$ and $W$), applying it downstream in the `Aqk` and `k_decayed_beta` steps instead. By keeping $\beta$ out of the matrix $M$ before inversion, the magnitude of the values entering the *solve_triangular* function was limited. This improved the condition number of the matrix $(I + M)$, reducing floating-point rounding errors during inversion.  
* High Hackability: Factoring the model's logic into standard block matrices makes it incredibly readable. If a researcher wants to experiment with non-causal bidirectional masking, arbitrary block sizes, or modify the delta rule itself (e.g., swapping the $L2$ norm for something else), manipulating *solve_triangular* setup takes seconds. Modifying an intertwined fused Triton kernel for the same experiment may take days.
* It implements **Chunkwise Parallelization** during Training/Prefill stage and **Recurrent** $O(1)$ constant-time generation during decoding phase.
* This KDA implementation is more expressive and uses a low rank adaptation for memory reduction.  


__Architecture Design__  

![alt text](assets/MimiKoKo_D1.png)  

![alt text](assets/MimiKoKoD1_decoder.png)  

![alt text](assets/KDA_core.png)  


### MimiKoKo-M2 (GQA + Sliding window, with attention sink)  

__M2__ is a pre-norm, causal language model that pairs **Grouped Query Attention** (GQA) with ***sink-aware sliding-window*** local attention, YaRN-extended RoPE with magnitude scaling, QK RMSNorm and SwiGLU feed-forward blocks, backed by a per-layer *sink + ring-buffer KV cache*.  

It maintains cross-platform training nature of previous MimiKoKo model family.  

* __Bounded Sink + Circular Ring KV Cache (LayerKVCache / KVCache)__: Permanently retains initial sink K/V slots while overwriting non-sink K/V entries in a fixed-size circular ring buffer, updating the cache only after attention runs to prevent current-chunk leakage.  
* `LayerKVCache` explicitly separates permanent prefix sinks from a circular recent buffer with strict next_position and stream-reset safeguards. This deals with the standard Sliding-window GQA issue where it often either drops early context completely (hurting long-stream stability/perplexity) or relies on dense/unbounded caches.  
* (***Highlight***) __Chunked Local Attention with Pure-PyTorch GQA__  
Instead of relying solely on fused SDPA/FlashAttention kernels, it computes bounded query/key chunks using explicit grouped head reshaping. Even with a sliding window, computing attention all at once for a large batch of queries creates a big temporary grid of scores `(queries × keys)`. This local chunking, breaks that work into smaller bites:
    - To keep memory spikes low. 
    - Only grabbing the keys for those queries which are actually needed.  
    - Makes GQA head grouping cheaper per step. 
    - Tune speed vs. memory. 


__Architecture Design__  

![alt text](assets/GQA-SW_wAttentionSink.jpeg) 

![alt text](assets/GQSWA_model.jpeg) 


-------------------  

### GQA vs MHA (training on Text+Code+Math)  

![alt text](assets/GQA_vs_MHA.png)  


-------------------

## 🧠 Inference  

Integrated `min_p` and `temp` filtering to select the best token.  

```python 
    prompt = "The cat is a"
    gen_token_count = 512

    print(f"\nGenerating with Min-P...")
    gen_st_time = time.perf_counter()

    token_ids = generate(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt.strip(),
        device=device,
        max_new_tokens=gen_token_count,
        temp=0.5,
        min_p=0.1,
        use_cache=True
    )
```  

There are few optimizations that have been left out, which are normally geared towards Linux environment.  
(Compile, Grouped GEMMs, FlashAttention kernel, ...)

________________  

## 📈 Training Run Stats  

__*Resource usage comparison*__ =>  

1) **MixGPT**  

    Comparing Multi-Head Attention, for __Dense__ and __MoE__ config >>>  

    ```
    org_context_length = 1024  
    scale_factor = 2  
    d_model = 1024  
    num_heads = 16  
    num_layers = 8  
    hidden_dim_multiplier = 6

    num_experts= 2 
    top_k_experts = 1 
    hidden_dim_multplier_perexp = 2

    tot_steps = 2500  
    batch_size = 2  
    grad_accum_steps = 1  
    ```  

    ***MoE*** (Total param: 138.78M | Active: 88.45M)  
    * Training runtime: 1458.85 s  
    * GPU VRAM: 5.8 GB  
    * Avg. Step time: 0.5725 s  

    ***Dense*** (Total param: 138.77M)  
    * Training runtime: 1802.65 s  
    * GPU VRAM: 8.2 GB  
    * Avg. Step time: 0.6502 s  

    With `bf16` precision one can reach this max scale on a free Colab GPU:  

    ```
    org_context_length: 2048  
    scale: 2  
    model_dim: 1536  
    num_heads: 16  
    num_layers: 12  

    (14.4 GB GPU)  
    Total parameters: 459.86M
    ```  

2) **MimiKoKo-M1**  
    For MLA, one can use these approx. max configs on a free Colab GPU:  

    ```
    (MoE) 
    d_model: int = 1536
    num_heads: int = 16
    num_layers: int = 12
    org_context_length: int = 1024 
    ... 
    MoEArgs(num_experts=3, top_k_experts=1, hidden_dim_multplier_perexp=2, first_moe_layer=2) 

    (Dense) 
    d_model: int = 2048
    num_heads: int = 16
    num_layers: int = 12
    org_context_length: int = 1024 
    hidden_dim_multiplier: int = 4 
    ```  

    Max param count:  
    ***MoE >>>  
    Total parameters: 610.48M  
    Active: 327.36M | Shared: 185.80224M  
    GPU: 13.9 GB***  

    ***FF >>>  
    Total parameters: 566.44M  
    GPU: 13.4 GB***  


Fastest inference time was for Dense variant with kv-cache ON.  


---

## 📊 Performance & Resource Utilization Benchmark (MHA vs MLA)  

A comprehensive comparison of Multi-Head Attention (MHA) vs. Multi-Head Latent Attention (MLA) architectures under both Dense and Mixture of Experts (MoE) configurations.

### ⚙️ Evaluation Configurations  

* **Core Architecture:** $d_{model} = 1024$, 16 Heads, 8 Layers, Context Length = 1024, Dropout = 0.1 
* **MoE Parameters:** 4 Experts, Top-2 Routing ($k=2$) 
* **Precision:** BF16 mixed precision  

---

### 🚀 Hardware Profile & Convergence Summary  

__Training__  

| Model Variant | Total Params | Active Params | Avg Step Time | GPU VRAM | Final Accuracy | Training Steps |
| --- | --- | --- | --- | --- | --- | --- |
| **MHA Dense** *(MixGPT)* | 123.03 M | 123.03 M | 0.2080 s | 4.3 GB | 99.71% | 2,500 |
| **MHA MoE** *(MixGPT)* | 240.50 M | 139.84 M | 0.2949 s | 5.3 GB | 99.37% | 2,500 |
| **MLA Dense** *(MimiKoKo-M1)** | 134.05 M | 134.05 M | 0.1971 s | 4.2 GB | 99.51% | 5,280 |
| **MLA MoE** *(MimiKoKo-M1)** | 251.52 M | 150.86 M | 0.2816 s | 5.3 GB | 99.46% | 5,280 |

> ***Note:*** MLA configurations leverage low-rank projection parameters ($q_{lora\_rank} = 512$, $kv_{lora\_rank} = 256$) to sustain throughput.

__Inference__  

| Model Variant | GPU Memory (GB) ↓ | Throughput (tokens/sec) ↑ | Architecture Style |
| --- | --- | --- | --- |
| **MixGPT-Dense** | 1.1 | 130.0 | Dense |
| **MiimiKoKo-Dense** | 1.0 | 92.5 | Dense |
| **MixGPT-MoE** | 1.8 | 70.0 | Mixture of Experts (MoE) |
| **MimiKoKo-MoE** | 1.6 | 50.0 | Mixture of Experts (MoE) |


### 🔑 Key Takeaways  

*For Training* ...  
1. **Latent Compression Efficiency**  
Despite having a slightly larger absolute parameter footprint (~11M more) due to the low-rank projection matrices, MLA (MimiKoKo-M1) consistently outperforms MHA in compute speed. It yields a 5.2% speedup in Dense configurations and a 4.5% speedup in MoE setups.  

2. **Memory Footprint Optimization**  
MLA manages to decrease or maintain peak GPU memory consumption compared to MHA (4.2 GB vs 4.3 GB in Dense modes), despite carrying more parameters. This demonstrates the hardware advantages of compressing the Key-Value (KV) cache into a low-dimensional latent space during execution.  

*During Inference*, MLA clearly shows memory saving but at the cost of throughput speed. Under these config, **MLA_wDense** network is the best choice, for both training and inference cycles.  

---

### 📈 Hardware Resource Utilization  

__Training__  

![alt text](assets/hardware_comparison.png)  

__Inference__  

![alt text](assets/inference_comparison_fig.png)

________  


