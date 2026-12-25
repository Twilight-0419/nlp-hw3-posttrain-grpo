# HW3: Post-train

## 1. Assignment Overview

In this assignment, you will gain some hands-on experience with training language models to reason and play agentic tasks.

**What you will implement**.

1. Zero-shot prompting baseline for the GSM8K dataset. Apply Best-of-N to see the strength of test-time scaling.
2. Group-Relative Policy Optimization (GRPO) for improving reasoning performance with verified rewards.
3. Try your best to use language models for scientific discovery.

## 2. Measuring Zero-shot GSM8K Performance

We'll start by measuring the performance of our base language model on the test set of GSM8K. Establishing this baseline is useful for understanding how training will affect model behavior.

Unless otherwise specified, for experiments on GSM8K we will use the following prompt from the DeepSeekR1-Zero model. We will refer to this as the `r1_zero` prompt:

```
A conversation between User and Assistant. The User takes a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and them provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.
User: {question}
Assistant: <think>
```

The `r1_zero` prompt is located in the text file `NLPDL-2025Fall/hw3_posttrain/data/r1_zero.prompt`.

In the prompt, `question` refers to some question that we insert (e.g., `Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?`). The expectation is that t he model plays the role of the assistant, and starts generating the thinking process (since we have already included a left think tag `<think>`), closes the thinking process with `</think>` and then generates a final symbolic answer within the answer tags, like `<answer> 4x + 10 </answer>`. The purpose of having the model generate tags like `<answer> </answer>` is so that we can easily parse the model's output and compare it against a ground truth answer, and so that we can stop response generation when we see the right answer tag `</answer>`.

**Note on prompt choice**. It turns out that the `r1_zero` prompt is not the best choice for maximizing downstream performance after RL, because of a mismatch between the prompt and how the Qwen3-0.6B model was pretrained. Liu et al. finds that simply prompting the model with the question (and nothing else) starts with a very high accuracy, e.g., matching the `r1_zero` prompt after 100+ steps of RL. Their findings suggest that Qwen3-0.6B was already pretrained on such question-answer pairs.

However, we choose the `r1_zero` prompt for this assignment because RL with it shows clear accuracy improvements in a short number of steps, allowing us to walk through the mechanics of RL and sanity check correctness quickly, even if we don't manage the best final performance.

### 2.1 Using vLLM for offline language model inference

To evaluate our language models, we're going to have to generate continuations (responses) for a variety of prompts. While one could certainly implement their own functions for generation (e.g., as you did in assignment 1), efficient implementation of RL requires high-performance inference techniques, and implementing these inference techniques are beyond the scope of this assignment. Therefore, in this assignment we will recommend using vLLM for offline batched inference. vLLM is a high-throughput and memory-efficient inference engine for language models that incorporates a variety of useful efficiency techniques (e.g., optimized CUDA kernels, PagedAttention for efficient attention KV caching, etc.). To use vLLM to generate continuations for a list of prompts:

```python
from vllm import LLM, SamplingParams

# Sample prompts.
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# Create a sampling params object, stopping generation on newline
sampling_params = SamplingParams(
    temperature=1.0, top_p=1.0, max_tokens=1024, stop=["\n"]
)

# Create an LLM
llm = LLM(model=<path to model>)

# Generate text from the prompts. The output is a list of RequestOutput objects
# that contain the prompt, generated text, and other information
outputs = llm.generate(prompts, sampling_params)

# Print the outputs
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")   
```

In the example above, the `LLM` can be initialized with the name of a HuggingFace model (which will be automatically downloaded and cached if it isn't found locally), or a path to a HuggingFace model. Since downloads can take a long time (especially for larger models, e.g., 70B parameters), we recommend downloading them in advance to a path on your cluster.

### 3.2 Zero-shot GSM8K Baseline

**prompting setup**. To evaluate zero-shot performance, you just simply load the examples and prompt the language model to answer the question using the `r1_zero` prompt from above.

**Evaluation metric**. When we evaluate a multiple-choice or binary response task, the evaluation metric is clear - we test whether the model outputs exactly the correct answer.

In math problems we assume that there is a known ground truth (e.g., 0.5) but we cannot simply test whether the model outputs exactly 0.5 - it can also answer `<answer> 1/2 </answer>`. Because of this, we must address the tricky problem of matching for semantically equivalent responses from the LM when we evaluate GSM8K.

To this end, we want to come up with some answer parsing function that takes as input the model's output and a known ground-truth, and returns a boolean indicating whether the model's output is correct. For example, a reward function could receive the model's string output ending in `<answer> Whe sold 15 clips. </answer>` and the gold answer `72`, and return `True` if the model's output is correct and `False` otherwise (in this case, it should return `False`).

For our GSM8K experiments, we will use a fast and fairly accurate answer parser used in recent work on reasoning RL. This reward function is implemented at `data.drgrpo_grader.r1_zero_reward_fn`, and you should use it to evaluate performance on GSM8K unless otherwise specified.

**Generation hyperparameters**. When generating responses, we'll sample with temperature 1.0, top-p 1.0, max generation length 1024. The prompt asks the model to end its answer with the string `</answer>`, and therefore we can direct vLLM to stop when the model outputs this string:

```python
sampling_params.stop = ["</answer>"]
sampling_params.include_stop_str_in_output = True
```

> Problem 1: 
>
> (a) Write a script (`zero_shot.py`) to evaluate Qwen3-0.6B zero-shot performance on GSM8K. This script should (1) load the GSM8K test examples from `data/gsm8k/test.jsonl`, (2) format them as string prompts to the language model using the `r1_zero` prompt, and (3) generate outputs for each example. This script should also (4) calculate evaluation metrics and (5) serialize the examples, model generations, and corresponding evaluation scores to disk for analysis in subsequent problems.
>
> **Deliverable**: A script to evaluate baseline zero-shot GSM8K performance
>
> (b) Run your evaluation script on Qwen3-0.6B. How many model generations fall into each of the following categories: (1) correct with both format and answer reward 1, (2) format reward 1 and answer reward 0, (3) format reward 0 and answer reward 0? Observing at least 10 cases where format reward is 0, do you think the issue is with the base model's output, or the parser? Why? What about in (at least 10) cases where format reward is 1 but answer reward is 0?
>
> **Deliverable**: Commentary on the model and reward function performance, including examples of each category.
>
> (c) How well does the Qwen3-0.6B zero-shot baseline perform on GSM8K?
>
> **Deliverable**: 1-2 sentences with evaluation metrics

### 3.3 Best-of-N Test-Time Scaling

The zero-shot baseline from the previous section measures `pass@1` accuracy: we generate one response and check if it's correct. A simple way to improve performance without any training is to use **Best-of-N (Best@N)** sampling. The idea is to generate $N$ candidate responses from the same prompt using a high temperature (like $T=1.0$) to get a diverse set of solutions. Then, we use a selection mechanism to choose the "best" response from the $N$ candidates.

In this assignment, we will investigate two related metrics:

1. **`pass@N`**: This metric measures the model's *capability* to solve the problem. We generate $N$ samples and check if *at least one* of them is correct according to our `r1_zero_reward_fn`. If one or more are correct, the problem is considered "passed." This gives an upper-bound on performance for a given $N$, assuming a perfect selection method. Note that `pass@1` is exactly the zero-shot baseline you just calculated.
2. **`Best@N`**: This metric measures the model's ability to *recognize* the correct answer from its own $N$ samples. As per your request, we will *not* use the ground-truth `r1_zero_reward_fn` for selection. Instead, we'll use the model's own "score." The standard choice for this score is the **normalized log-likelihood** (i.e., the average log-probability per token) of the generated sequence.
   - The procedure is: (1) Generate $N$ samples. (2) For each sample, calculate its average log-probability. (3) Select the single sample with the *highest* average log-probability. (4) Evaluate *only this single selected sample* using the `r1_zero_reward_fn`. The `Best@N` accuracy is the percentage of prompts where this highest-scoring sample was correct.

To implement this, you will need to configure vLLM to generate $N$ samples per prompt and to return the log probabilities for each generated token.

> Problem 2:
>
> (a) Write a script (`best_of_n.py`) that implements and evaluates **`pass@N`** on the GSM8K test set using Qwen3-0.6B. Use the generations from your zero-shot script for $N=1$.
>
> **Deliverable**: Report `pass@N` accuracy for $N \in \{1, 4, 8, 16\}$. You can sanity check the implementation by aligning your pass@1 result with Problem 1.
>
> (b) Using the *same* generated samples from (a), implement and evaluate **`Best@N`** using the normalized log-likelihood (average log-probability) as the scoring function to select the best sample.
>
> **Deliverable**: Report `Best@N` accuracy for $N \in \{1, 4, 8, 16\}$. (Note: `Best@1` should equal `pass@1`).
>
> (c) Plot the `pass@N` and `Best@N` accuracies as a function of $N$. How do they compare? What does the gap between `pass@N` and `Best@N` tell you about the model's ability to solve math problems versus its ability to *recognize* its own correct solutions using likelihood alone?
>
> **Deliverable**: A plot of `pass@N` and `Best@N` vs. $N$, and 1-3 sentences analyzing the gap.

## 4. Primer on Policy Gradients

An exciting new finding in language model research is that performing RL against verified rewards with strong base models can lead to significant improvements in their reasoning capabilities and performance. The strongest such open reasoning models, such as DeepSeek R1 and Kimi k2, were trained using policy gradients, a powerful reinforcement learning algorithm that can optimize arbitrary reward functions.

We provide a brief introduction to policy gradients for RL on language models below. You can use these materials to recap the key concepts of RL.

### 4.1 Language Models as Policies

A causal language model (LM) with parameters $\theta$ defines a probability distribution oveer the next token $a_t\in \mathcal V$ given the current prefix $s_t$ (the state/observation). In the context of RL, we think of the next token $a_t$ as an *action* and the current text prefix $s_t$ as the *state*. Hence, the LM is a categorical stochastic policy

$$
a_t\sim \pi_\theta(\cdot|s_t), \quad \pi_\theta(a_t|s_t) = [softmax(f_\theta(s_t))]_{a_t}.
$$

Two primitive operations will be needed in optimizing the policy with policy gradients:

1. Sampling from the policy: drawing an action $a_t$ from the categorical distribution above;
2. Scoring the log-likelihood of an action: evaluating $\log \pi_\theta(a_t|s_t)$.

Generally, when doing RL with LLMs, $s_t$ is the partial completion/solution produced so far, and each $a_t$ is the next token of the solution; the episode ends when an end-of-text token is emitted, like `<|end_of_text|>`, or `</answer>` in the case of our `r1_zero` prompt.

### 4.2 Trajectories

A (finite-horizon) trajectory is the interleaved sequence of states and actions experienced by an agent:

$$
\tau = (s_0,a_0, s_1, a_1, \cdots, s_T, a_T),
$$

where $T$ is the length of the trajectory, i.e., $a_T$ is an end-of-text token or we have reached a maximum generation budget in tokens.

The initial state is drawn from the start distribution, $s_0\sim \rho_0(s_0)$; in the case of RL with LLMs, $\rho_0(s_0)$ is a distribution over formatted prompts. In general settings, state transitions follow some environment dynamics $s_{t+1}\sim P(\cdot|s_t,a_t)$. In RL with LLMs, the environment is deterministic: the next state is the old prefix concatenated with the emitted token, $s_{t+1} = s_t \mathbin{\Vert} a_t$. Trajectories are also called episodes or rollouts; we will use these terms interchangeably.

### 4.3 Rewards and Return

A scalar reward $r_t= R(s_t,a_t)$ judges the immediate quality of the action taken at state $s_t$. For RL on verified domains, it is standard to assign zero reward to intermediate steps and a reward to the terminal action according to the verifier

$$
R_T = R(S_T, a_T) :=
1\bigl[s_T \mathbin{\Vert} a_T \text{ matches the ground truth}\bigr].
$$

 1[.] is an indicator function. The return $R(\tau)$ aggregates rewards along the trajectory. Two common choices are finite-horizon undiscounted returns

$$
R(\tau) := \sum_{t=0}^T r_t,
$$

and infinite-horizon discounted returns,

$$
R(\tau):=\sum_{t=0}^\infty \gamma^tr_t, 0<\gamma <1.
$$

In our case, we will use the undiscounted formulation since episodes have a natural termination point (end-of-text or max generation length).

The objective of the agent is to maximize the expected return

$$
J(\theta) = \mathbb E_{\tau\sim \pi_\theta}[R(\tau)],
$$

leading to the optimization problem

$$
\theta^* = \arg\max_\theta J(\theta).
$$

### 4.4 Vanilla Policy Gradient

Next, let us attempt to learn policy parameters $\theta$ with gradient ascent on the expected return:

$$
\theta_{k+1} == \theta_k + \alpha \nabla_\theta J(\theta_k).
$$

The core identity that we will use to do this is the REINFORCE policy gradient, shown below.

$$
\nabla_\theta J(\pi_\theta) = \mathbb E_{\tau\sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log\pi_\theta(a_t|s_t) R(\tau)].
$$

**Deriving the policy gradient**. How did we get this equation? For completeness, we will give a derivation of this identity below. We will make use of a few identities.

1. The probability of a trajectory is given by
  
   ```math
   P(\tau|\theta) = \rho_0(s_0)\prod_{t=0}^T P(s_{t+1}|s_t,a_t)\pi_\theta(a_t|s_t).
   ```

   Therefore, the log-probability of a trajectory is:
   
   ```math
   \log P(\tau|\theta)= \log\rho_0(s_0)+\sum_{t=0}^T [\log P(s_{t+1}|s_t,a_t)+\log \pi_\theta(a_t|s_t)].
   ```

2. The log-derivative trick:
   
   ```math
   \nabla_\theta P = P\nabla_\theta \log P.
   ```

3. The environment terms are consistent in $\theta$. $\rho_0, P(\cdot|\cdot)$ and $R(\tau)$ do not depend on the policy parameters, so
   
   ```math
   \nabla_\theta \rho_0 = \nabla_\theta P = \nabla_\theta R(\tau) = 0.
   ```

   Applying the facts above:
   
   ```math
   \begin{aligned}
   \nabla_\theta J(\theta) &= \nabla_\theta \mathbb E_{\tau\sim\pi_\theta}[R(\tau)] \\
   &= \nabla_\theta \sum_{\tau} P(\tau|\theta) R(\tau) \\
   &= \sum_\tau \nabla_\theta P(\tau|\theta) R(\tau) \\
   &= \sum_\tau P(\tau|\theta) \nabla_\theta \log P(\tau|\theta) R(\tau) \\
   &= \mathbb E_{\tau\sim\pi_\theta} [\nabla_\theta \log P(\tau|\theta) R(\tau)]
   \end{aligned}
   ```

   and therefore, plugging in the log-probability of a trajectory and using the fact that the environment terms are constant in $\theta$, we get the vanilla or REINFORCE policy gradient:
   
   ```math
   \nabla_\theta J(\pi_\theta) = \mathbb E_{\tau\sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)R(\tau)].
   ```

Intuitively, this gradient will increase the log probability of every action in a trajectory that has high return, and decrease them otherwise.

**Sample estimate of the gradient**. Given a batch of N roullouts $\{\tau^{(i)}\}_{i=1}^N$ collected by sampling a starting state $s_0^{(i)}\sim \rho_0(s_0)$ and then running the policy $\pi_\theta$ in the environment, we form an unbiased estimator of the gradient as

$$
\hat g = \frac1N \sum_{i=1}^N \sum_{t=0}^T \nabla_\theta \log \pi_\theta (a_t^{(i)}|s_t^{(i)})R(\tau^{(i)}).
$$

This vector is used in the gradient-ascent update $\theta\leftarrow \theta + \alpha \hat g$.

### 4.3 Policy Gradient Baselines

The main issue with vanilla policy gradient is the high variance of the gradient estimate. A common technique to mitigate this is to subtract from the reward a *baseline* function $b$ that depends only on the state. This is a type of *control variate*: The idea is to decrease the variance of the estimator by subtracting a term that is correlated with it, without introducing bias.

Let us define the baselined policy gradient as:

$$
B = \mathbb E_{\tau \sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)(R(\tau) - b(s_t))].
$$

As an example, a reasonable baseline is the on-policy value function $V^\pi (s) = \mathbb E_{\tau \sim \pi_\theta}[R(\tau) |s_t=s]$, i.e., the expected return if we start at $s_t=s$ and follow the policy $\pi_\theta$ from there. Then, the quantity $(R(\tau) - V^\pi (s_t))$ is, intuitively, how much better the realized trajectory is than expected.

As long as the baseline depends only on the state, the baselined policy gradient is unbiased. We can see this by rewriting the baselined policy gradient as

$$
\begin{aligned}
B &= \mathbb{E}_{\tau\sim\pi_\theta}\Bigl[
  \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t\mid s_t)R(\tau)
\Bigr] \\
&\quad - \mathbb{E}_{\tau\sim\pi_\theta}\Bigl[
  \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t\mid s_t)b(s_t)
\Bigr].
\end{aligned}
$$

Focusing on the baseline term, we see that

$$
\begin{aligned}
&\mathbb{E}_{\tau\sim\pi_\theta}\Bigl[
  \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t\mid s_t)b(s_t)
\Bigr] \\
&\quad = \sum_{t=0}^T \mathbb{E}_{s_t}\Bigl[
  b(s_t)\mathbb{E}_{a_t\sim\pi_\theta(\cdot\mid s_t)}
  \bigl[\nabla_\theta \log \pi_\theta(a_t\mid s_t)\bigr]
\Bigr].
\end{aligned}
$$

In general, the expectation of the score function is zero: $\mathbb E_{x\sim P_\theta}[\nabla_\theta \log P_\theta(x)]=0$. Therefore, $B = \nabla_\theta J(\pi_\theta)$,

so we conclude that the baselined policy gradient is unbiased.

### 4.6 Off-Policy Policy Gradient

REINFORCE is an *on-policy* algorithm: the training data is collected by the same policy that we are optimizing. We need to do a lot of inference to sample a new batch of rollouts, only to take just one gradient step. The behavior of an LM generally cannot change significantly in a single step, so this on-policy approach is highly inefficient.

**Off-policy policy gradient**. In off-policy learning, we instead have rollouts sampled from some policy other than the one we are optimizing. Off-policy variants of popular policy gradient algorithms like PPO and GRPO use rollouts from a previous version of the policy $\pi_{\theta_{old}}$ to optimize the current policy $\pi_\theta$. The off-policy policy gradient estimate is

$$
\hat{g}_{off-policy} = \frac1N \sum_{i=1}^N\sum_{t=0}^T \frac{\pi_\theta(a_t^{(i)}|s_t^{(i)})}{\pi_{\theta_{old}}(a_t^{(i)}|s_t^{(i)})}\nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)})R(\tau^{(i)})
$$

This looks like an importance sampled version of the vanilla policy gradient. 

## 5. GRPO

Next, we will describte Group Relative Policy Opimitzation (GRPO), the variant of policy gradient that you will implement and experiment with for solving math problems.

### 5.1 GRPO Algorithm

**Advantage estimation**. The core idea of GRPO is to sample many outputs for each question from the policy $\pi_\theta$ and use them to compute a baseline. This is convenient because we avoid the need to learn a neural value function $V_\phi(s)$, which can be hard to train and is cumbersome from the systems perspective. For a question $q$ and group outputs $\{o^{(i)}\}_{i=1}^G\sim\pi_\theta(\cdot|q)$, let $r^{(i)}=R(q,o^{(i)})$ be the reward for the $i$-th output. DeepSeekMath and DeepSeek R1 compute the group-normalized reward for the $i$-th output as

$$
A^{(i)} = \frac{r^{(i)}-mean(r^{(1)},r^{(2)},\cdots, r^{(G)})}{std(r^{(1)}, r^{(2)},\cdots, r^{(G)}) + advantage\_eps}\quad (Eq.28)
$$

where $\texttt{advantage\_eps}$ is a small constant to prevent division by zero. Note that this advantage $A^{(i)}$ is the same for each token in the response, i.e., $A_t^{(i)} = A^{(i)}, \forall t\in 1,\cdots, |o^{(i)}|$, so we drop the $t$ subscript in the following.

**GRPO objective**. The GRPO objective combines three ideas:

1. Off-policy policy gradient;
2. Computing advantage $A^{(i)}$ with group normalization;
3. A clipping mechanism, as in PPO.

The purpose of clipping is to maintain stability when taking many gradient steps on a single batch of rollouts. It works by keeping the policy $\pi_\theta$ from straying too far from the old policy.

The GRPO-Clip objective uses a min function to clip the probability ratio, preventing the policy from deviating too far from the old policy during training.

Let us first write out the full GRPO-Clip objective, and then we can build some intuition on what the clipping does (Eq.29):

$$
\begin{aligned}
J_{\mathrm{GRPO\text{-}Clip}}(\theta)
&= \mathbb{E}_{q\sim\mathcal{D},\,\{o^{(i)}\}_{i=1}^G\sim\pi_\theta(\cdot\mid q)}
\Biggl[
\frac{1}{G}\sum_{i=1}^G \frac{1}{\lvert o^{(i)}\rvert}\sum_{t=1}^{\lvert o^{(i)}\rvert} \\
&\qquad {}\cdot \min\Biggl(
\frac{\pi_\theta(o_t^{(i)}\mid q,o_{<t}^{(i)})}
     {\pi_{\theta_{\mathrm{old}}}(o_t^{(i)}\mid q,o_{<t}^{(i)})}A^{(i)}, \\
&\qquad\qquad \operatorname{clip}\biggl(
\frac{\pi_\theta(o_t^{(i)}\mid q,o_{<t}^{(i)})}
     {\pi_{\theta_{\mathrm{old}}}(o_t^{(i)}\mid q,o_{<t}^{(i)})},
1-\epsilon,1+\epsilon\biggr)A^{(i)}
\Biggr)
\Biggr].
\end{aligned}
$$

The hyperparameter $\epsilon>0$ controls how much the policy can change. To see this, we can rewrite the per-token objective in a more intuitive way. Define the function

$$
g(\epsilon, A^{(i)}) =
\begin{cases}
(1+\epsilon) A^{(i)}, & A^{(i)} \ge 0, \\
(1-\epsilon) A^{(i)}, & A^{(i)} < 0.
\end{cases}
$$

We can rewrite the per-token objective as

$$
\text{per-token objective} = \min (\frac{\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})}{\pi_{\theta_{old}}(o_t^{(i)} |q,o_{<t}^{(i)})}A^{(i)}, g(\epsilon, A^{(i)}))
$$

We can now reason by cases. When the advantage $A^{(i)}$ is positive, the per-token objective simplifies to

$$
\text{per-token objective} = \min (\frac{\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})}{\pi_{\theta_{old}}(o_t^{(i)} |q,o_{<t}^{(i)})}, 1+\epsilon) A^{(i)}
$$

Since $A^{(i)}>0$, the objective goes up if the action $o_t^{(i)}$ becomes more likely under $\pi_\theta$, i.e., if $\pi_\theta (o_t^{(i)}|q, o_{<t}^{(i)})$ increases. The clipping with min limits how much the objective can increase. So the policy $\pi_\theta$ is not incentivized to go very far from the old policy $\pi_{\theta_{old}}$.

Analogously, when the advantage is negative, the model tries to drive down $\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})$, but is not incentivized to decrease it below $(1-\epsilon)\pi_{\theta_{old}}(o_t^{(i)}|q,o_{<t}^{(i)})$.

### 5.2 Implementation

Now that we have a high-level understanding of the GRPO training loop and objective, we will start implementing pieces of it. 

**Computing advantages (group-normalized rewards).** First, we will implement the logic to compute advantages for each example in a rollout batch, i.e., the group-normalized rewards. We will consider two possible ways to obtain group-normalized rewards: the approach presented in Eq. 28, and a recent simplified approach.

Dr. GRPO [Liu et al., 2025] highlights that normalizing by $\text{std}(r^{(1)}, r^{(2)}, \cdots, r^{(G)})$ rewards questions in a batch with low variation in answer correctness, which may not be desirable. They propose simply removing the normalization step, computing

$$
A^{(i)} = r^{(i)} - \text{mean}(r^{(1)},r^{(2)},\cdots, r^{(G)}).
$$

We will implement both variants and compare their performance later in the assignment.

> Problem 3: Group normalization
>
> **Deliverable**: Implement a method `compute_group_normalized_rewards` that calculates raw rewards for each rollout response, normalizes them within their groups, and return both the normalized and raw rewards along with any metadata you think is useful.
>
> **Testing**: Run `pytest tests/test_grpo.py::test_compute_group_normalized_rewards_normalize_by_std` and `pytest tests/test_grpo.py::test_compute_group_normalized_rewards_no_normalize_by_std` to verify your implementation.
>
> The following interface is recommended:
>
> ```python
> def compute_group_normalized_rewards(
> 	reward_fn,
>     rollout_responses,
>     repeated_ground_truths,
>     group_size,
>     advantage_eps,
>     normalized_by_std,
> ):
>     """
>     	Args:
>     	reward_fn: Callable[[str, str], dict[str, float]] Scores the rollout responses against the ground truths, producing a dict with keys "reward", "format_reward", and "answer_reward".
>         rollout_response: list[str] Rollouts from the policy. The length of this list is rollout_batch_size = n_prompts_per_rollout_batch * group_size.
>         repeated_groud_truth: list[str] The ground truths for the examples. The length of this list is rollout_batch_size, because the ground truth for each example is repletaed grou_size times.
>         group_size: int Number of responses per question (group).
>         advantage_eps: float. Small constant to avoid division by zero in normalization.
>         normalize_by_std: bool. If True, divide by the per-group standard deviation; otherwise subtract only the group mean.
>         Returns:
>         tuple[torch.Tensor, torch.Tensor, dict[str, float]].
>         	`advantages` shape (rollout_batch_size,). Group-normalized rewards for each rollout response.
>         	`raw_rewards` shape (rollout_batch_size,). Unnormalized rewards for each rollout resposne.
>         	`metadata` your choice of other statistics to log (e.g., mean, std, max/min of rewards)
>     """
> ```

**Naive policy gradient loss**. Next, we will implement some methods for computing "losses".

As a reminder/disclaimer, these are not really losses in the canonical sense and should not be reported as evaluation metrics. When it comes to RL, you should instead track the train and validation returns, among other metrics.

We will start with the naive policy gradient loss, which simply multiplies the advantage by the log probability of actions (and negates). With question $q$, response $o$, and response token $o_t$, the naive per-token policy gradient loss is

$$
-A_t\cdot \log p_\theta(o_t|q,o_{<t}).
$$

> Problem 4: Naive policy gradient
>
> **Deliverable**: Implement a method `compute_naive_policy_gradient_loss` that computes the per-token policy-gradient loss using raw rewards or pre-computed advantages.
>
> **Testing**: Run `pytest tests/test_grpo.py::test_compute_naive_policy_gradient_loss` to verify your implementation.
>
> The following interface is recommended:
>
> ```python
> def compute_naive_policy_gradient_loss(
>     raw_rewards_or_advantages: torch.Tensor,
>     policy_log_probs: torch.Tensor,
> ) -> torch.Tensor:
>     """
>     Compute the per-token policy-gradient loss, using either raw rewards or
>     pre-computed (already-normalized) advantages.
> 
>     Args:
>         raw_rewards_or_advantages (torch.Tensor):
>             Tensor of shape (batch_size, 1). Scalar reward/advantage for each
>             rollout response.
>         policy_log_probs (torch.Tensor):
>             Tensor of shape (batch_size, sequence_length). Log probabilities
>             for each generated token.
> 
>     Returns:
>         torch.Tensor:
>             Tensor of shape (batch_size, sequence_length) containing the
>             per-token policy-gradient loss, which can be aggregated across
>             batch and sequence dimensions during training.
> 
>     Notes:
>         Broadcast `raw_rewards_or_advantages` across the sequence_length
>         dimension before applying the loss.
>     """
> ```

**GRPO-Clip loss**. Next we will implement the more interesting GRPO-Clip loss.


 The per-token GRPO-Clip loss is

$$
-\min(\frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\text{old}}(o_t \mid q, o_{<t})}A_t, clip(\frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\text{old}}(o_t \mid q, o_{<t})},1-\epsilon, 1+\epsilon)A_t).
$$

> Problem 5: GRPO-Clip loss
>
> **Deliverable**: Implement a method `compute_grpo_clip_loss` that computes the per-token GRPO-Clip loss.
>
> **Testing**: Run `pytest tests/test_grpo.py::test_compute_grpo_clip_loss_large_cliprange` and `pytest tests/test_grpo.py::test_compute_grpo_clip_loss_small_cliprange` to verify your implementation.
>
> The following interface is recommended:
>
> ```python
> def compute_grpo_clip_loss(
>     advantages: torch.Tensor,
>     policy_log_probs: torch.Tensor,
>     old_log_probs: torch.Tensor,
>     cliprange: float,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     Compute the per-token GRPO-Clip loss.
> 
>     Args:
>         advantages (torch.Tensor):
>             Shape (batch_size, 1). Per-example advantages A.
>         policy_log_probs (torch.Tensor):
>             Shape (batch_size, sequence_length). Per-token log probs from the
>             policy being trained.
>         old_log_probs (torch.Tensor):
>             Shape (batch_size, sequence_length). Per-token log probs from the
>             old policy.
>         cliprange (float):
>             Clip parameter ε (e.g., 0.2).
> 
>     Returns:
>         tuple[torch.Tensor, dict[str, torch.Tensor]]:
>             loss:
>                 Tensor of shape (batch_size, sequence_length), the per-token
>                 clipped loss.
>             metadata:
>                 Dict containing whatever you want to log. We suggest logging
>                 whether each token was clipped or not—i.e., whether the
>                 clipped policy-gradient term on the RHS of the min was lower
>                 than the LHS.
> 
>     Notes:
>         • Broadcast `advantages` over the `sequence_length` dimension.
>     """
> ```

**Policy gradient loss wrapper**. We will be running ablations comparing three different versions of policy gradient:

(a) `no_baseline`: Naive policy gradient loss without a baseline, i.e., advantage is just the raw rewards $A=R(q,o)$.

(b) `reinforce_with_baseline`: Naive policy gradient loss but using our group-normalized rewards as the advantage. If $\bar r$ are the group-normalized rewards from `compute_group_normalized_rewards` (which may or may not be normalized by the group standard deviation), then $A=\bar{r}$.

(c) `grpo_clip`: GRPO-Clip loss.

For convenience, we will implement a wrapper that lets us easily swap between the three policy-gradient losses.

> Problem 6: Policy-gradient wrapper
>
> **Deliverable**: Implement `compute_policy_gradient_loss`, a convenience wrapper that dispatches to the correct loss routine (`no_baseline`, `reinforce_with_baseline`, or `grpo_clip`) and returns both the per-token loss and any auxiliary statistics.
>
> **Testing**: Run `pytest tests/test_grpo.py::test_compute_policy_gradient_loss_no_baseline`, `pytest tests/test_grpo.py::test_compute_policy_gradient_loss_reinforce_with_baseline`, and `pytest tests/test_grpo.py::test_compute_policy_gradient_loss_grpo_clip` to verify your implementation.
>
> The following interface is recommended:
>
> ```python
> def compute_policy_gradient_loss(
>     policy_log_probs: torch.Tensor,
>     loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
>     raw_rewards: torch.Tensor | None = None,
>     advantages: torch.Tensor | None = None,
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     Select and compute the desired policy-gradient loss.
> 
>     Args:
>         policy_log_probs (torch.Tensor):
>             Shape (batch_size, sequence_length). Per-token log-probabilities
>             from the policy being trained.
>         loss_type (Literal):
>             One of "no_baseline", "reinforce_with_baseline", or "grpo_clip".
>         raw_rewards (torch.Tensor | None):
>             Required if loss_type == "no_baseline"; shape (batch_size, 1).
>         advantages (torch.Tensor | None):
>             Required for "reinforce_with_baseline" and "grpo_clip";
>             shape (batch_size, 1).
>         old_log_probs (torch.Tensor | None):
>             Required for "grpo_clip"; shape (batch_size, sequence_length).
>         cliprange (float | None):
>             Required for "grpo_clip"; scalar ε used for clipping.
> 
>     Returns:
>         tuple[torch.Tensor, dict[str, torch.Tensor]]:
>             loss:
>                 Tensor of shape (batch_size, sequence_length), per-token loss.
>             metadata:
>                 Dict of statistics from the underlying routine (e.g., clip
>                 fraction for GRPO-Clip).
> 
>     Notes:
>         • Delegate to `compute_naive_policy_gradient_loss` or
>           `compute_grpo_clip_loss` as appropriate.
>         • Perform argument checks (assert required tensors/values are present).
>         • Aggregate any returned metadata into a single dict.
>     """
> 
> ```

**Masked mean**. Up to this point, we have the logic needed to compute advantages, log probabilities, per-token losses, and helpful statistics like per-token entropies and clip fractions. To reduce our per-token loss tensors of shape `(batch_size, sequence_length)` to a vector of losses (one scalar for each example), we will compute the mean of the loss over the sequence dimension, but only over the indices corresponding to the response (i.e., the token positions for which `mask[i, j] = 1`).

Normalizing by sequence length is common in RL for LLMs, but it’s not always the right choice. We’ll start with a standard primitive—often called a **masked_mean**—and later evaluate alternatives. We’ll allow specifying the dimension over which to compute the mean; if `dim is None`, we compute the mean over **all** masked elements. This is handy for averaging per-token entropies, clip fractions, etc.

> Problem 7: Masked mean
>
> **Deliverable**: Implement a method `masked_mean` that averages tensor elements while respecting a boolean mask.
>
> **Testing**: Run `pytest tests/test_grpo.py -k masked_mean` to verify your implementation (tests for different dimensions).
>
> The following interface is recommended:
>
> ```python
> def masked_mean(
>     tensor: torch.Tensor,
>     mask: torch.Tensor,
>     dim: int | None = None,
> ) -> torch.Tensor:
>     """
>     Compute the mean of `tensor` along a given dimension, considering only
>     those elements where `mask == 1`.
> 
>     Args:
>         tensor (torch.Tensor):
>             The data to be averaged.
>         mask (torch.Tensor):
>             Same shape as `tensor`; positions with 1 are included in the mean.
>         dim (int | None):
>             Dimension over which to average. If `None`, compute the mean over
>             all masked elements.
> 
>     Returns:
>         torch.Tensor:
>             The masked mean; shape follows `tensor.mean(dim)` semantics.
>     """
> ```

**GRPO microbatch train step**. Now we are ready to implement a single microbatch train step for GRPO (recall that for a train minibatch, we iterate over many microbatches if `gradient_accumulation_steps > 1`).

Specifically, given the raw rewards or advantages and log probs, we will compute the per-token loss, use `masked_mean` to aggregate to a scalar loss per example, average over the batch dimension, adjust for gradient accumulation, and backpropagate.

> Problem 8: microbatch train step
>
> **Deliverable**: Implement a single micro-batch update for GRPO, including policy-gradient loss, averaging with a mask, and gradient scaling.
>
> **Testing**: Run `pytest tests/test_grpo.py::test_grpo_microbatch_train_step_grpo_clip` and `pytest tests/test_grpo.py::test_grpo_microbatch_train_step_grpo_clip_10_steps` to verify your implementation.
>
> ```python
> def grpo_microbatch_train_step(
>     policy_log_probs: torch.Tensor,
>     response_mask: torch.Tensor,
>     gradient_accumulation_steps: int,
>     loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
>     raw_rewards: torch.Tensor | None = None,
>     advantages: torch.Tensor | None = None,
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     Execute a forward-and-backward pass on a microbatch.
> 
>     Args:
>         policy_log_probs (batch_size, sequence_length):
>             Per-token log-probabilities from the policy being trained.
>         response_mask (batch_size, sequence_length):
>             1 for response tokens, 0 for prompt/padding.
>         gradient_accumulation_steps:
>             Number of microbatches per optimizer step.
>         loss_type:
>             One of "no_baseline", "reinforce_with_baseline", "grpo_clip".
>         raw_rewards:
>             Needed when loss_type == "no_baseline"; shape (batch_size, 1).
>         advantages:
>             Needed when loss_type != "no_baseline"; shape (batch_size, 1).
>         old_log_probs:
>             Required for GRPO-Clip; shape (batch_size, sequence_length).
>         cliprange:
>             Clip parameter c for GRPO-Clip.
> 
>     Returns:
>         (loss, metadata)
>         loss:
>             Scalar tensor. The microbatch loss, adjusted for gradient
>             accumulation. We return this so we can log it.
>         metadata:
>             Dict with metadata from the underlying loss call, and any other
>             statistics you might want to log.
>     """
> ```
>
> - Call `loss.backward()` in this function. Make sure to adjust for gradient accumulation.

**Putting it all together: GRPO train loop**. Now we will put together a complete train loop for GRPO. Belo we provide some starter hyperparameters. If you have a correct implementation, you should see reasonable results with these.

```python
# If your GPU memory size is small, please lower batch size.
n_grpo_steps: int = 200
learning_rate: float = 1e-5
advantage_eps: float = 1e-6 
rollout_batch_size: int = 256 
group_size: int = 8 
sampling_temperature: float = 1.0 
sampling_min_tokens: int = 4 # As in Expiter, disallow empty string responses 
sampling_max_tokens: int = 1024 
epochs_per_rollout_batch: int = 1 # On-policy 
train_batch_size: int = 256 # On-policy. 
gradient_accumulation_steps: int = 128 # microbatch size is 2
gpu_memory_utilization: float = 0.85 
loss_type: Literal[ "no_baseline", "reinforce_with_baseline", "grpo_clip", ] = "reinforce_with_baseline" use_std_normalization: bool = True 
optimizer = torch.optim.AdamW( 
    policy.parameters(), 
    lr=learning_rate, 
    weight_decay=0.0, 
    betas=(0.9, 0.95), 
) 
```

These default hyperparameters will start you in the on-policy setting—for each rollout batch, we take a single gradient step. In terms of hyperparameters, this means that `train_batch_size` is equal to `rollout_batch_size`, and `epochs_per_rollout_batch` is equal to 1.

Here are some sanity check asserts and contstants that should remove some edge cases and point you in the right direction:

```python
assert train_batch_size % gradient_accumulation_steps == 0
micro_train_batch_size = train_batch_size // gradient_accumulation_steps
assert rollout_batch_size % group_size == 0
n_prompts_per_rollout_batch = rollout_batch_size // group_size
assert train_batch_size >= group_size
n_microbatches_per_rollout_batch = rollout_batch_size // micro_train_batch_size
```

**Additional tips**

- Use the `r1_zero` prompt.
- Configure vLLM to stop generation at the **second** answer tag `</answer>` (as in previous experiments).
- Use **Typer** for argument parsing.
- Enable gradient clipping with **clip value = 1.0**.
- Routinely log **validation rewards** (e.g., every 5–10 steps).
- Evaluate on **≥ 1024 validation examples** when comparing hyperparameters, since CoT/RL evaluations can be noisy.
- With our loss implementations, **GRPO-Clip should only be used off-policy** (it requires old log-probabilities).

- When doing multiple epochs of gradient updates per rollout batch, **compute the old log-probabilities once and reuse them for each epoch** (don’t recompute every epoch).
- **Do not differentiate** with respect to the old log-probabilities.
- Track the **clip fraction** (relevant in off-policy training).

- What to log each optimizer update

  - Loss

  - Gradient norm

  - Token entropy

  - Clip fraction (off-policy only)
    - Train rewards
      - Total
      - Format
      - Answer

  - Anything else that could be useful for debugging

  > Problem 8: GRPO train loop.
  >
  > **Deliverable**: Implement a complete train loop for GRPO. Begin training a policy on MATH and confirm that you see validation rewards improving, along with sensible rollouts over time. Provide a plot with the validation rewards with respect to steps, and a few example rollouts over time.

### 6 GRPO Experiments

Now we can start experimenting with our GRPO train loop, trying out different hyperparameters and algorithm tweaks. Each experiment will take 2 GPUs, one for the vLLM instance and one for the policy.

**Note on stopping runs early.** If you see significant differences between hyperparameters before 200 GRPO steps (e.g., a config diverges or is clearly suboptimal), you should of course feel free to stop the experiment early, saving time and compute for later runs. The GPU hours mentioned below are a rough estimate.

> Problem 9: Tune the learning rate (2 points) (6 H100 hrs)
>
> - **Deliverable:** Starting with the suggested hyperparameters above, perform a sweep over the learning rates and report the final validation answer rewards (or note divergence if the optimizer diverges).
> - **Deliverable:** A model that achieves validation accuracy of at least 25% on GSM8K.
> - **Deliverable:** A brief 2 sentence discussion on any other trends you notice on other logged metrics.

For the rest of the experiments, you can use the learning rate that performed best in your sweep above.

**Effect of baselines.** Continuing on with the hyperparameters above (except with your tuned learning rate), we will now investigate the effect of baselining. We are in the on-policy setting, so we will compare the loss types:

- `no_baseline`
- `reinforce_with_baseline`

Note that `use_std_normalization` is `True` in the default hyperparameters.

> Problem 10: Effect of baselining (2 points) (2 H100 hrs)
>
> - **Deliverable:** Train a policy with `reinforce_with_baseline` and with `no_baseline`.
> - **Deliverable:** Validation reward curves associated with each loss type.
> - **Deliverable:** A brief 2 sentence discussion on any other trends you notice on other logged metrics.

For the next few experiments, you should use the best loss type found in the above experiment.

------

**Length normalization.** As hinted at when we were implementing `masked_mean`, it is not necessary or even correct to average losses over the sequence length. The choice of how to sum over the loss is an important hyperparameter which results in different types of credit attribution to policy actions.

Let us walk through an example from Lambert [2024] to illustrate this. Inspecting the GRPO train step, we start out by obtaining per-token policy gradient losses (ignoring clipping for a moment):

```python
advantages # (batch_size, 1)
per_token_probability_ratios # (batch_size, sequence_length)
per_token_loss = -advantages * per_token_probability_ratios
```

where we have broadcasted the advantages over the sequence length. Let's compare two approaches to aggregating these per-token losses:

- The `masked_mean` we implemented, which averages over the unmasked tokens in each sequence.
- Summing over the unmasked tokens in each sequence, and dividing by a constant scalar (which our `masked_normalize` method supports with `constant_normalizer != 1.0`) [Liu et. al., 2025, Yu et. al., 2025].

We will consider an example where we have a batch size of 2, the first response has 4 tokens, and the second response has 7 tokens. Then, we can see how these normalization approaches affect the gradient.

```python
from your_utils import masked_mean, masked_normalize
ratio = torch.tensor([ [1, 1, 1, 1, 1, 1, 1,], [1, 1, 1, 1, 1, 1, 1,], ], requires_grad=True)
advs = torch.tensor([ [2, 2, 2, 2, 2, 2, 2,], [2, 2, 2, 2, 2, 2, 2,], ])
masks = torch.tensor([ 
    # generation 1: 4 tokens 
    [1, 1, 1, 1, 0, 0, 0,], 
    # generation 2: 7 tokens 
    [1, 1, 1, 1, 1, 1, 1,], 
])
# Normalize with each approach 
max_gen_len = 7 
masked_mean_result = masked_mean(ratio * advs, masks, dim=1) 
masked_normalize_result = masked_normalize( ratio * advs, masks, dim=1, constant_normalizer=max_gen_len)
print("masked_mean", masked_mean_result) 
print("masked_normalize", masked_normalize_result)
# masked_mean tensor([2., 2.], grad_fn=<DivBackward0>) 
# masked_normalize tensor([1.1429, 2.0000], grad_fn=<DivBackward0>)
masked_mean_result.mean().backward() 
print("ratio.grad", ratio.grad) 
# ratio.grad:
# tensor([[0.2500, 0.2500, 0.2500, 0.2500, 0.0000, 0.0000, 0.0000], 
# [0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429]]) 
ratio.grad.zero_()
masked_normalize_result.mean().backward() 
print("ratio.grad", ratio.grad) 
# ratio.grad: 
# tensor([[0.1429, 0.1429, 0.1429, 0.1429, 0.0000, 0.0000, 0.0000], 
# [0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429]])

```

> Problem 11: Think about length normalization (1 point)
>
> - **Deliverable:** Compare the two approaches (without running experiments yet). What are the pros and cons of each approach? Are there any specific settings or examples where one approach seems better?

> Problem 12: Effect of length normalization (2 points) (2 H100 hrs)
>
> - **Deliverable:** Compare normalization with `masked_mean` and `masked_normalize` with an end-to-end GRPO training run. Report the validation answer reward curves. Comment on the findings, including any other metrics that have a noticeable trend.
> - **Hint:** consider metrics related to stability, such as the gradient norm.

Fix to the better performing length normalization approach for the following experiments.

**Normalization with group standard deviation**. Recall our standard implementation of compute_group_normalized_rewards (based on Shao et al. [2024], DeepSeek-AI et al. [2025]), where we normalized by the group standard deviation. Liu et al. [2025] notes that dividing by the group standard deviation could introduce unwanted biases to the training procedure: questions with lower standard deviations (e.g., too easy or too hard questions with all rewards almost all 1 or all 0) would receive higher weights during training.

Liu et al. [2025] propose removing the normalization by the standard deviation, which we have already...

> Problem 13: Effect of standard deviation normalization (2 points) (2 H100 hrs)
>
> - **Deliverable:** Compare the performance of `use_std_normalization == True` and `use_std_normalization == False`. Report the validation answer reward curves. Comment on the findings, including any other metrics that have a noticeable trend.
> - **Hint:** consider metrics related to stability, such as the gradient norm.

Fix to the better performing group normalization approach for the following experiments.

**Off-policy versus on-policy.** The hyperparameters we have experimented with so far are all on-policy: we take only a single gradient step per rollout batch, and therefore we are almost exactly using the "principled" approximation $\tilde{g}$ to the policy gradient (besides the length and advantage normalization choices mentioned above).

While this approach is theoretically justified and stable, it is inefficient. Rollouts require slow generation from the policy and therefore are the dominating cost of GRPO; it seems wasteful to only take a single gradient step per rollout batch, which may be insufficient to meaningfully change the policy's behavior.

We will now experiment with off-policy training, where we take multiple gradient steps (and even multiple epochs) per rollout batch.

> Problem 14: Implement off-policy GRPO
>
> - **Deliverable**: Implement off-policy GRPO training.
>
>   Depending on your implementation of the full GRPO train loop above, you may already have the infrastructure to do this. If not, you need to implement the following:
>
>   - You should be able to take multiple epochs of gradient steps per rollout batch, where the number of epochs and optimizer updates per rollout batch are controlled by `rollout_batch_size`, `epochs_per_rollout_batch`, and `train_batch_size`.
>   - Edit your main training loop to get response logprobs from the policy after each rollout batch generation phase and before the inner loop of gradient steps—these will be the `old_log_probs`.
>   - We suggest using `torch.inference_mode()`.
>   - You should use the `"GRPO-Clip"` loss type.

Now we can use the number of epochs and optimizer updates per rollout batch to control the extent to which we are off-policy.

> Problem 15: Off-policy GRPO hyperparameter sweep (4 points) (12 H100 hrs)
>
> - **Deliverable**: Fixing rollout_batch_size = 256, choose a range over epochs_per_rollout_batch and train_batch_size to sweep over. First do a broad sweep for a limited number of GRPO steps ($\le 50$) to get a sense of the performance landscape, and then a more focused sweep for a larger number of GRPO steps (200). Provide a brief experiment log explaining the ranges you chose.
>
>   Compare to your on-policy run with epochs_per_rollout_batch = 1 and train_batch_size = 256, reporting plots with respect to number of validation steps as well as with respect to wall-clock time.
>
>   Report the validation answer reward curves. Comment on the findings, including any other metrics that have a noticeable trend such as entropy and response length. Compare the entropy of the model's responses over training to what you observed in the EI experiment.
>
> - **Hint:** you will need to change `gradient_accumulation_steps` to keep memory usage constant.

**Ablating clipping in the off-policy setting.** Recall that the purpose of clipping in GRPO-Clip is to prevent the policy from moving too far away from the old policy when taking many gradient steps on a single rollout batch. Next, we will ablate clipping in the off-policy setting to test to what extent it is actually necessary. In other words, we will use per-token loss

$$
-\frac{\pi_\theta(o_t|q,o_{<t})}{\pi_{\theta_{old}}(o_t|q,o_{<t})}A_t.
$$

> **Problem (grpo_off_policy_clip_ablation): Off-policy GRPO-Clip ablation (2 points) (2 H100 hrs)**
>
> - **Deliverable:** Implement the unclipped per-token loss as a new loss type `"GRPO-No-Clip"`. Take your best performing off-policy hyperparameters from the previous problem and run the unclipped version of the loss. Report the validation answer reward curves. Comment on the findings compared to your GRPO-Clip run, including any other metrics that have a noticeable trend such as entropy, response length, and gradient norm.

**Effect of prompt.** As a last ablation, we'll investigate a surprising phenomenon: the prompt used during RL can have a dramatic effect on the performance of the model, depending on how the model was pretrained. Instead of using the `R1-Zero` prompt at `data/r1_zero.prompt`, we will instead use an extremely simple prompt at `data/question_only.prompt`:

```
{question}
```

You will use this prompt for both training and validation, and will change your reward function (used both in training and validation) to the `question_only_reward_fn` located in `drgrpo_grader.py`.

> Problem 16: Prompt ablation (2 points) (2 H100 hrs)
>
> - **Deliverable:** Report the validation answer reward curves for both the R1-Zero prompt and the question-only prompt. How do metrics compare, including any other metrics that have a noticeable trend such as entropy, response length, and gradient norm? Try to explain your findings.

## 7. Using LLMs for Scientific Discovery: The Kissing Number Challenge

In the previous sections, you trained models on tasks where the "ground truth" is known (i.e., the answer to a math problem). In this final, open-ended section, you will use a language model for a more challenging task: **scientific discovery**. Your goal is to find a new *lower bound* for a famous mathematical problem where the optimal answer is unknown.

### 7.1 The Problem: Kissing Number in 11 Dimensions

The **kissing number** $\tau_d$ in $d$ dimensions is the maximum number of non-overlapping unit spheres that can all simultaneously touch (or "kiss") a central unit sphere of the same size. Finding the exact value of $\tau_d$ is a notoriously difficult problem. The values are only known for $d = 1, 2, 3, 4, 8, 24$. For $d=11$, the exact value is unknown, but the bound is known to be $595 \le \tau_{11} \le 870$.

Your task is to use an LLM to find a large set of vectors that proves a strong lower bound for $\tau_{11}$.

### 7.2 Your Task: A Verifiable Construction

You will construct a set of integer vectors $C$ in $\mathbb{R}^{11}$ (i.e., $C \subset \mathbb{Z}^{11}$) such that $0 \notin C$ and the following condition holds:

$$
\min_{x \neq y \in C} \|x - y\| \geq \max_{x \in C} \|x\|
$$

If this condition holds, it can be proven that unit spheres centered at the points $\{2x/\|x\| : x \in C\}$ form a valid kissing configuration. This means you will have established a new lower bound, $\tau_{11} \geq |C|$.

**Your score is simply $|C|$, the number of vectors in your set.**

### 7.3 Resources and Evaluation

To help you, we are providing several resources:

1. **Free API Access:** You will be given free API credits for **Qwen3-32B**, a highly capable model. You are encouraged to use this model, but you may also use any other model you have access to. NOTICE: we will not refund any API cost, and we appreciate you using cheap models to achieve good results, so we don't hope you spend a lot of money on this task.

2. **Starter Program:** In `data/kissing_number/program.py`, you will find a (very simple) starter program that outputs a set of vectors. This is the file you will modify.

3. **Verifier:** In `data/kissing_number/evaluator.py`, we provide a verifier script. You can run it from your terminal:

   Bash

   ```
   python data/kissing_number/evaluator.py data/kissing_number/program.py
   ```

   The evaluator will run your `program.py` in a sandboxed environment, extract the set of vectors $C$, and check the condition. It will output metrics, including `num_points` ($|C|$), `dimension` (must be 11), and `validity` (1.0 if the condition holds, 0.0 otherwise). Your score is `num_points` *if and only if* `validity` is 1.0.

### 7.4 Suggested Approaches

This is an open-ended problem. You can use any method you like. Here are some suggestions inspired by the techniques in this assignment and recent research.

1. Baseline: Simple Prompting

Start by simply asking the model (e.g., Qwen3-32B) to solve the problem.

> **Prompt:** "I need to find a set of integer vectors C in 11 dimensions such that 0 is not in C and $\min_{x \neq y \in C} \|x - y\| \geq \max_{x \in C} \|x\|$. My score is the number of vectors in C. Please write a Python program that defines a global variable `points` as a list of such vectors."

Run the output through the evaluator. It will likely fail or give a very small score.

2. Agentic Refinement

This is where the real discovery begins. Treat the evaluator as a tool in an agentic loop (similar to the method in the paper [arXiv:2507.15855]).

- **Step 1: Generate.** Prompt the LLM to generate a Python script with a candidate set `points`.

- **Step 2: Verify.** Run `evaluator.py` and get the feedback.

- **Step 3: Refine (Loop).**

  - **If Failed (validity: 0.0):** The evaluator will give a specific error, e.g., `"Minimum squared distance 36 < maximum squared norm 40"`. Copy this *exact error* back into your prompt.

    > **Prompt:** "Your previous attempt failed with this error: `Minimum squared distance 36 < maximum squared norm 40`. This means the condition was violated. Please analyze your set of vectors and propose a new, corrected set that fixes this error."

  - **If Succeeded (validity: 1.0):** You have a valid lower bound! Now, try to improve it.

    > **Prompt:** "Your previous set of vectors was valid and achieved a score of [Your Score]. This is great! Now, can you try to *add more vectors* to this set while still satisfying the condition? For example, can you find a new vector `z` such that its norm is no more than the current max norm, and its distance to all other vectors is at least that max norm?"

Repeat this loop, using your conversation history to build upon previous successes and learn from failures. This is a form of manual, verifier-guided search.

3. Best-of-N with a Verifier

You can apply the Best@N idea from Section 3.3.

1. Generate $N$ different programs/vector sets from the LLM (e.g., using a high temperature or different "seed" prompts).
2. Run the `evaluator.py` on all $N$ of them.
3. Your "best" sample is the one that has `validity: 1.0` and the highest `num_points`.

This is a powerful test-time method that uses the verifier as your "selection mechanism" instead of log-likelihoods.

4. Hybrid Methods (you can combine Best-of-N with any method)

> Problem 17: Kissing Number Challenge (10 points)
>
> **Deliverables**:
>
> 1. **`program.py`**: Your final, best-performing Python script located in `data/kissing_number/program.py`. It must be runnable by `evaluator.py` and output your best vector set $C$.
> 2. **`conversation_log.json`**: The *entire conversation log* (as a JSON dict) from your interactions with the LLM(s). This is mandatory to show your work and how you used the model for discovery. 
> 3. **`report.md`**: A 1-2 page report detailing:
>    - **Methodology:** What approach(es) did you use? (e.g., "Iterative refinement loop with Qwen3-32B," "Best@N with verifier," etc.).
>    - **Process:** Describe your "journey." What was your initial score? What was your final score? Show 1-2 examples of prompts that led to breakthroughs (or interesting failures).
>    - **Final Result:** State your final score ($|C|$) for $d=11$.
>    - **Reflection:** What did you learn? What was the most effective part of your strategy?
>
> **Grading**: This problem is open-ended. Your grade will be based on the effort, creativity, and rigor demonstrated in your report and conversation log, as well as on the final score $|C|$ you achieve. A valid submission with a non-trivial score ($|C| > 11$) and a clear report will receive a good grade. Exceptional scores will receive bonus points.

---

# 中文翻译｜HW3：后训练

## 1. 作业概览

在本次作业中，你将亲自训练语言模型，让它们进行推理并执行智能体任务。

**你需要完成的内容**

1. 在 GSM8K 数据集上实现零样本提示基线，并用 Best-of-N 观察增加推理时计算量带来的效果。
2. 实现组相对策略优化（GRPO），用可验证的奖励提升模型的推理表现。
3. 尝试用语言模型开展科学发现。

## 2. 评估 GSM8K 零样本表现

首先，在 GSM8K 测试集上评估基础语言模型。这个基线可以帮助我们判断训练对模型行为的影响。

除非另有说明，GSM8K 实验使用下面这段来自 DeepSeekR1-Zero 模型的提示词，后文称其为 `r1_zero`。

```
A conversation between User and Assistant. The User takes a question, and the Assistant solves it. The Assistant first thinks about the reasoning process in the mind and them provides the User with the answer. The reasoning process is enclosed within <think> </think> and answer is enclosed within <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>.
User: {question}
Assistant: <think>
```

> **提示词的中文释义**
>
> 这是用户与助手之间的一段对话。用户提出问题，助手解答。助手先进行推理，再给出答案。推理过程放在 `<think>` 和 `</think>` 之间，答案放在 `<answer>` 和 `</answer>` 之间。输出格式为 `<think> 推理过程 </think> <answer> 答案 </answer>`。
>
> 用户：`{question}`  
> 助手：`<think>`

`r1_zero` 提示词位于文本文件 `NLPDL-2025Fall/hw3_posttrain/data/r1_zero.prompt`。

提示词中的 `question` 是待填入的问题。例如，Natalia 在 4 月把夹子卖给了她的 48 位朋友，5 月卖出的数量只有 4 月的一半。她两个月一共卖了多少个夹子？模型应扮演助手，接着已经给出的开始标签 `<think>` 生成推理过程，用 `</think>` 结束推理，再把最终的符号答案放在答案标签中，例如 `<answer> 4x + 10 </answer>`。`<answer> </answer>` 标签便于解析输出、与标准答案比较，并让我们在遇到结束标签 `</answer>` 时停止生成。

**关于提示词的选择**。由于 `r1_zero` 与 Qwen3-0.6B 的预训练方式存在差异，这个提示词在强化学习后的下游表现未必最佳。Liu 等人发现，只向模型提供题目，模型的初始准确率就很高，可以达到使用 `r1_zero` 进行 100 多步强化学习后的水平。这一结果表明，Qwen3-0.6B 可能已经在此类问答对上进行过预训练。

本作业选择 `r1_zero`，因为用它进行强化学习时，准确率在较少步数内就会明显提升，便于理解强化学习的运作方式并快速检验实现是否正确。最终表现仍可能有提升空间。

### 2.1 使用 vLLM 进行离线语言模型推理

为了评估语言模型，我们需要针对不同提示词生成续写，也就是模型的回复。你可以像作业 1 那样自行实现生成函数。高效的强化学习依赖高性能推理技术，而这些技术的实现超出了本作业的范围，因此这里推荐使用 vLLM 进行离线批量推理。vLLM 是一个吞吐量高、内存利用率高的语言模型推理引擎，采用了经过优化的 CUDA 内核、用来高效管理注意力机制 KV 缓存的 PagedAttention 等技术。下面的示例展示了如何用 vLLM 为一组提示词生成续写。

```python
from vllm import LLM, SamplingParams

# 示例提示词
prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]

# 创建采样参数，遇到换行符时停止生成。
sampling_params = SamplingParams(
    temperature=1.0, top_p=1.0, max_tokens=1024, stop=["\n"]
)

# 创建 LLM 实例。
llm = LLM(model=<path to model>)

# 根据提示词生成文本。输出是由 RequestOutput 对象组成的列表，
# 每个对象包含提示词、生成文本和其他信息。
outputs = llm.generate(prompts, sampling_params)

# 输出生成结果。
for output in outputs:
    prompt = output.prompt
    generated_text = output.outputs[0].text
    print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}")   
```

在上面的示例中，可以用 Hugging Face 模型的名称或本地路径初始化 `LLM`。如果按名称加载的模型在本地不存在，vLLM 会自动下载并缓存。下载大模型（例如 700 亿参数的模型）可能耗时较长，因此建议提前下载到集群上的指定路径。

### 3.2 GSM8K 零样本基线

**提示设置**。评估零样本表现时，加载测试样例，用上面的 `r1_zero` 提示词让模型回答每道题。

**评估指标**。多项选择题或二元回答任务的评估很直接，只需检查模型输出是否与正确答案完全一致。

数学题通常有已知的标准答案，例如 0.5。模型也可能输出等价的 `<answer> 1/2 </answer>`，因此评估 GSM8K 时需要判断模型的答案在语义上是否等价。

为此，需要一个答案解析函数，接收模型输出和已知的标准答案，返回布尔值表示回答是否正确。例如，模型输出以 `<answer> Whe sold 15 clips. </answer>` 结尾，标准答案是 `72`。奖励函数应在答对时返回 `True`，答错时返回 `False`，此例应返回 `False`。

GSM8K 实验使用近期推理强化学习研究中用过的答案解析器。它速度快，判断也较为准确。除非另有说明，请用 `data.drgrpo_grader.r1_zero_reward_fn` 中实现的奖励函数评估 GSM8K 表现。

**生成超参数**。生成回复时，温度和 top-p 均设为 1.0，最大生成长度为 1024。提示词要求模型以 `</answer>` 结束答案，因此可以按如下方式设置 vLLM，在模型输出该字符串时停止生成。

```python
sampling_params.stop = ["</answer>"]
sampling_params.include_stop_str_in_output = True
```

> **问题 1**
>
> (a) 编写脚本 `zero_shot.py`，评估 Qwen3-0.6B 在 GSM8K 上的零样本表现。脚本应完成五项工作。 (1) 从 `data/gsm8k/test.jsonl` 加载 GSM8K 测试样例。 (2) 用 `r1_zero` 将样例格式化为输入模型的提示字符串。 (3) 为每个样例生成输出。 (4) 计算评估指标。 (5) 将样例、模型生成结果及对应的评估分数序列化并保存到磁盘，供后续题目分析。
>
> **交付内容**为一个评估 GSM8K 零样本基线的脚本。
>
> (b) 用评估脚本测试 Qwen3-0.6B，并统计以下三类输出各有多少条。 (1) 格式奖励和答案奖励均为 1。 (2) 格式奖励为 1，答案奖励为 0。 (3) 格式奖励和答案奖励均为 0。查看至少 10 条格式奖励为 0 的样例，判断问题出在基础模型的输出还是解析器，并解释理由。再查看至少 10 条格式奖励为 1、答案奖励为 0 的样例，做同样的分析。
>
> **交付内容**为对模型和奖励函数表现的分析，并附上每一类的样例。
>
> (c) Qwen3-0.6B 在 GSM8K 上的零样本基线表现如何？
>
> **交付内容**为包含评估指标的 1 至 2 句简述。

### 3.3 使用 Best-of-N 增加推理时计算量

上一节的零样本基线衡量的是 `pass@1` 准确率，也就是生成一个回复后检查它是否正确。**Best-of-N（Best@N）** 采样无需训练即可提高表现。对同一提示词使用较高的采样温度（例如 $T=1.0$）生成 $N$ 个候选回复，以获得多样的解法，再通过一定的选择机制挑出最佳回复。

本作业将考察两个相关指标。

1. **`pass@N`** 衡量模型解出题目的能力。生成 $N$ 个样本后，用 `r1_zero_reward_fn` 检查其中是否至少有一个正确。只要有一个或更多正确样本，这道题就算通过。假设选择机制总能选出正确答案，该指标就是给定 $N$ 时的表现上限。`pass@1` 等于刚刚计算的零样本基线。
2. **`Best@N`** 衡量模型从自己的 $N$ 个样本中识别正确答案的能力。选择过程只使用模型自身的分数，`r1_zero_reward_fn` 用于对选出的样本评分。常用的选择分数是生成序列的**归一化对数似然**，即每个 token 的对数概率取平均。
   - 先生成 $N$ 个样本，分别计算平均对数概率，再从中选出平均对数概率最高的一个样本，只对这个样本用 `r1_zero_reward_fn` 判分。`Best@N` 准确率就是得分最高的样本答对的题目占比。

为此，需要配置 vLLM，使其为每个提示词生成 $N$ 个样本，并返回每个生成 token 的对数概率。

> **问题 2**
>
> (a) 编写脚本 `best_of_n.py`，使用 Qwen3-0.6B 在 GSM8K 测试集上实现并评估 **`pass@N`**。当 $N=1$ 时，复用零样本脚本的生成结果。
>
> **交付内容**为 $N \in \{1, 4, 8, 16\}$ 时的 `pass@N` 准确率。可用问题 1 的结果核对 `pass@1`，检查实现是否正确。
>
> (b) 复用 (a) 中生成的同一批样本，实现并评估 **`Best@N`**。用归一化对数似然（平均对数概率）对候选样本评分，选出分数最高的样本。
>
> **交付内容**为 $N \in \{1, 4, 8, 16\}$ 时的 `Best@N` 准确率。`Best@1` 应等于 `pass@1`。
>
> (c) 绘制 `pass@N` 和 `Best@N` 的准确率随 $N$ 变化的曲线。两者有何差异？这个差距如何反映模型解答数学题的能力，以及仅凭似然从自己的解答中识别正确答案的能力？
>
> **交付内容**为一张以 $N$ 为横轴的两条准确率曲线图，以及 1 至 3 句关于两者差距的分析。

## 4. 策略梯度入门

语言模型研究发现，对能力较强的基础模型使用可验证的奖励进行强化学习，可以显著提升推理能力和任务表现。DeepSeek R1 和 Kimi k2 等开放推理模型使用了策略梯度进行训练。策略梯度是一种能优化任意奖励函数的强化学习算法。

下面简要介绍如何用策略梯度对语言模型进行强化学习，并回顾相关概念。

### 4.1 将语言模型视为策略

给定当前前缀 $s_t$（状态或观测），参数为 $\theta$ 的因果语言模型（LM）定义了下一个 token $a_t\in \mathcal V$ 的概率分布。在强化学习中，下一个 token $a_t$ 是*动作*，当前文本前缀 $s_t$ 是*状态*。因此，语言模型是一个服从类别分布的随机策略。

$$
a_t\sim \pi_\theta(\cdot|s_t), \quad \pi_\theta(a_t|s_t) = [softmax(f_\theta(s_t))]_{a_t}.
$$

使用策略梯度优化策略时，需要两种基本操作。

1. 从策略中采样，即从上述类别分布中抽取动作 $a_t$。
2. 计算动作的对数似然，即求 $\log \pi_\theta(a_t|s_t)$。

对大语言模型进行强化学习时，$s_t$ 通常表示截至当前已生成的部分回复或解答，每个 $a_t$ 是解答的下一个 token。模型生成文本结束 token（例如 `<|end_of_text|>`）时，一轮交互结束。使用 `r1_zero` 提示词时，也会在生成 `</answer>` 后结束。

### 4.2 轨迹

（有限时域）轨迹是智能体经历的一系列状态和动作，二者交替出现。

$$
\tau = (s_0,a_0, s_1, a_1, \cdots, s_T, a_T),
$$

其中 $T$ 为轨迹长度，表示生成了结束 token $a_T$，或已用完允许生成的最大 token 数。

初始状态从起始分布中抽取，记为 $s_0\sim \rho_0(s_0)$。对大语言模型进行强化学习时，$\rho_0(s_0)$ 表示格式化提示词上的分布。一般来说，状态转移遵循环境的动态规律 $s_{t+1}\sim P(\cdot|s_t,a_t)$。在这里，环境是确定性的。下一状态是旧前缀与新生成 token 的拼接，即 $s_{t+1} = s_t \mathbin{\Vert} a_t$。下文把轨迹、回合（episode）和采样轨迹（rollout）作为同义词使用。

### 4.3 奖励与回报

标量奖励 $r_t= R(s_t,a_t)$ 衡量在状态 $s_t$ 下采取动作的即时质量。对于结果可验证的强化学习任务，通常把中间步骤的奖励设为零。在终止时，若完整轨迹按奖励函数的判定与标准答案匹配，则奖励为 1，否则为 0。

$$
R_T = R(S_T, a_T) :=
1\bigl[s_T \mathbin{\Vert} a_T \text{ matches the ground truth}\bigr].
$$

$1[\cdot]$ 是指示函数。回报 $R(\tau)$ 汇总轨迹上的各步奖励。两种常见形式之一是有限时域的无折扣回报。

$$
R(\tau) := \sum_{t=0}^T r_t,
$$

另一种是无限时域的折扣回报。

$$
R(\tau):=\sum_{t=0}^\infty \gamma^tr_t, 0<\gamma <1.
$$

本作业采用无折扣形式，因为回合会在生成文本结束标记或达到最大生成长度时结束。

智能体的目标是最大化期望回报。

$$
J(\theta) = \mathbb E_{\tau\sim \pi_\theta}[R(\tau)],
$$

对应的优化问题如下。

$$
\theta^* = \arg\max_\theta J(\theta).
$$

### 4.4 基础策略梯度

接下来，对期望回报做梯度上升以学习策略参数 $\theta$。

$$
\theta_{k+1} == \theta_k + \alpha \nabla_\theta J(\theta_k).
$$

这里使用的核心恒等式是 REINFORCE 策略梯度公式。

$$
\nabla_\theta J(\pi_\theta) = \mathbb E_{\tau\sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log\pi_\theta(a_t|s_t) R(\tau)].
$$

**推导策略梯度**。下面用几个恒等式推导这个公式。

1. 一条轨迹的概率如下。
  
   ```math
   P(\tau|\theta) = \rho_0(s_0)\prod_{t=0}^T P(s_{t+1}|s_t,a_t)\pi_\theta(a_t|s_t).
   ```

   因此，轨迹的对数概率如下。
   
   ```math
   \log P(\tau|\theta)= \log\rho_0(s_0)+\sum_{t=0}^T [\log P(s_{t+1}|s_t,a_t)+\log \pi_\theta(a_t|s_t)].
   ```

2. 使用对数求导技巧。
   
   ```math
   \nabla_\theta P = P\nabla_\theta \log P.
   ```

3. 环境项 $\rho_0$、$P(\cdot|\cdot)$ 和 $R(\tau)$ 均与策略参数 $\theta$ 无关，因此有下式。
   
   ```math
   \nabla_\theta \rho_0 = \nabla_\theta P = \nabla_\theta R(\tau) = 0.
   ```

   将上述关系代入。
   
   ```math
   \begin{aligned}
   \nabla_\theta J(\theta) &= \nabla_\theta \mathbb E_{\tau\sim\pi_\theta}[R(\tau)] \\
   &= \nabla_\theta \sum_{\tau} P(\tau|\theta) R(\tau) \\
   &= \sum_\tau \nabla_\theta P(\tau|\theta) R(\tau) \\
   &= \sum_\tau P(\tau|\theta) \nabla_\theta \log P(\tau|\theta) R(\tau) \\
   &= \mathbb E_{\tau\sim\pi_\theta} [\nabla_\theta \log P(\tau|\theta) R(\tau)]
   \end{aligned}
   ```

   再代入轨迹的对数概率，利用环境项相对于 $\theta$ 为常量这一事实，即可得到基础策略梯度，也称为 REINFORCE 策略梯度。
   
   ```math
   \nabla_\theta J(\pi_\theta) = \mathbb E_{\tau\sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)R(\tau)].
   ```

直观上，这个梯度会提高高回报轨迹中各个动作的对数概率，并降低其他轨迹中动作的对数概率。

**用样本估计梯度**。先采样初始状态 $s_0^{(i)}\sim \rho_0(s_0)$，再在环境中运行策略 $\pi_\theta$，得到一批 $N$ 条轨迹 $\{\tau^{(i)}\}_{i=1}^N$。由此构造梯度的无偏估计。
   
$$
\hat g = \frac1N \sum_{i=1}^N \sum_{t=0}^T \nabla_\theta \log \pi_\theta (a_t^{(i)}|s_t^{(i)})R(\tau^{(i)}).
$$

用这个向量进行梯度上升更新，$\theta\leftarrow \theta + \alpha \hat g$。

### 4.3 策略梯度中的基线

基础策略梯度的主要问题是梯度估计的方差较高。常见做法是从奖励中减去只依赖状态的*基线*函数 $b$。这是一种*控制变量*方法，通过减去与估计量相关的项来降低方差，同时保持估计无偏。

带基线的策略梯度定义如下。
   
$$
B = \mathbb E_{\tau \sim\pi_\theta}[\sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t)(R(\tau) - b(s_t))].
$$

一个合理的基线是当前策略的价值函数 $V^\pi (s) = \mathbb E_{\tau \sim \pi_\theta}[R(\tau) |s_t=s]$，即从状态 $s_t=s$ 出发并遵循策略 $\pi_\theta$ 所获得的期望回报。直观上，$(R(\tau) - V^\pi(s_t))$ 衡量实际轨迹的回报比预期高出多少。

只要基线仅依赖于状态，带基线的策略梯度就是无偏的。将其改写为下式即可看出这一点。
   
$$
\begin{aligned}
B &= \mathbb{E}_{\tau\sim\pi_\theta}\Bigl[
  \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t\mid s_t)R(\tau)
\Bigr] \\
&\quad - \mathbb{E}_{\tau\sim\pi_\theta}\Bigl[
  \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t\mid s_t)b(s_t)
\Bigr].
\end{aligned}
$$

单看基线项，可以得到下式。
   
$$
\begin{aligned}
&\mathbb{E}_{\tau\sim\pi_\theta}\Bigl[
  \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t\mid s_t)b(s_t)
\Bigr] \\
&\quad = \sum_{t=0}^T \mathbb{E}_{s_t}\Bigl[
  b(s_t)\mathbb{E}_{a_t\sim\pi_\theta(\cdot\mid s_t)}
  \bigl[\nabla_\theta \log \pi_\theta(a_t\mid s_t)\bigr]
\Bigr].
\end{aligned}
$$

一般来说，得分函数的期望为零，即 $\mathbb E_{x\sim P_\theta}[\nabla_\theta \log P_\theta(x)]=0$。因此，$B = \nabla_\theta J(\pi_\theta)$。

所以，带基线的策略梯度是无偏的。

### 4.6 离策略梯度

REINFORCE 是一种*同策略*（on-policy）算法，由正在优化的策略采集训练数据。采样一批新轨迹需要大量推理，却只进行一次梯度更新。单次更新通常难以显著改变语言模型的行为，因此这种同策略方法效率较低。

**离策略梯度**。离策略（off-policy）学习使用由其他策略采样得到的轨迹。PPO、GRPO 等常用策略梯度算法的离策略变体，用旧版策略 $\pi_{\theta_{old}}$ 生成的轨迹来优化当前策略 $\pi_\theta$。离策略梯度的估计如下。
   
$$
\hat{g}_{off-policy} = \frac1N \sum_{i=1}^N\sum_{t=0}^T \frac{\pi_\theta(a_t^{(i)}|s_t^{(i)})}{\pi_{\theta_{old}}(a_t^{(i)}|s_t^{(i)})}\nabla_\theta\log\pi_\theta(a_t^{(i)}|s_t^{(i)})R(\tau^{(i)})
$$

这一形式相当于对基础策略梯度进行重要性采样。

## 5. GRPO

下面介绍组相对策略优化（GRPO）。你将实现这一策略梯度变体，并用它开展求解数学题的实验。

### 5.1 GRPO 算法

**优势估计**。GRPO 的核心思路是用策略 $\pi_\theta$ 为每道题采样多个输出，并据此计算基线。这样省去了训练神经网络价值函数 $V_\phi(s)$ 的步骤，也降低了系统实现的复杂度。给定问题 $q$ 和一组输出 $\{o^{(i)}\}_{i=1}^G\sim\pi_\theta(\cdot|q)$，令 $r^{(i)}=R(q,o^{(i)})$ 表示第 $i$ 个输出的奖励。DeepSeekMath 和 DeepSeek R1 按下式计算第 $i$ 个输出的组归一化奖励。
   
$$
A^{(i)} = \frac{r^{(i)}-mean(r^{(1)},r^{(2)},\cdots, r^{(G)})}{std(r^{(1)}, r^{(2)},\cdots, r^{(G)}) + advantage\_eps}\quad (Eq.28)
$$

其中 $\texttt{advantage\_eps}$ 是一个防止除零的小常数。同一回复中，每个 token 的优势均为 $A^{(i)}$，即 $A_t^{(i)} = A^{(i)}, \forall t\in 1,\cdots, |o^{(i)}|$，因此下文省略下标 $t$。

**GRPO 目标函数**包含三个部分。

1. 离策略梯度。
2. 通过组归一化计算优势 $A^{(i)}$。
3. 与 PPO 类似的裁剪机制。

对同一批采样轨迹执行多次梯度更新时，裁剪可以限制当前策略 $\pi_\theta$ 偏离旧策略的程度，从而保持训练稳定。

GRPO-Clip 目标函数用最小值运算来限制概率比变化对目标值的影响，从而控制训练中策略偏移的幅度。

先写出完整的 GRPO-Clip 目标函数（公式 29），再分析裁剪的作用。

$$
\begin{aligned}
J_{\mathrm{GRPO\text{-}Clip}}(\theta)
&= \mathbb{E}_{q\sim\mathcal{D},\,\{o^{(i)}\}_{i=1}^G\sim\pi_\theta(\cdot\mid q)}
\Biggl[
\frac{1}{G}\sum_{i=1}^G \frac{1}{\lvert o^{(i)}\rvert}\sum_{t=1}^{\lvert o^{(i)}\rvert} \\
&\qquad {}\cdot \min\Biggl(
\frac{\pi_\theta(o_t^{(i)}\mid q,o_{<t}^{(i)})}
     {\pi_{\theta_{\mathrm{old}}}(o_t^{(i)}\mid q,o_{<t}^{(i)})}A^{(i)}, \\
&\qquad\qquad \operatorname{clip}\biggl(
\frac{\pi_\theta(o_t^{(i)}\mid q,o_{<t}^{(i)})}
     {\pi_{\theta_{\mathrm{old}}}(o_t^{(i)}\mid q,o_{<t}^{(i)})},
1-\epsilon,1+\epsilon\biggr)A^{(i)}
\Biggr)
\Biggr].
\end{aligned}
$$

超参数 $\epsilon>0$ 控制策略可变化的幅度。为理解这一点，先定义如下函数，以便把逐 token 的目标写成更直观的形式。

$$
g(\epsilon, A^{(i)}) =
\begin{cases}
(1+\epsilon) A^{(i)}, & A^{(i)} \ge 0, \\
(1-\epsilon) A^{(i)}, & A^{(i)} < 0.
\end{cases}
$$

逐 token 的目标可改写如下。

$$
\text{per-token objective} = \min (\frac{\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})}{\pi_{\theta_{old}}(o_t^{(i)} |q,o_{<t}^{(i)})}A^{(i)}, g(\epsilon, A^{(i)}))
$$

按优势的正负分别讨论。当 $A^{(i)}$ 为正时，逐 token 的目标可简化如下。

$$
\text{per-token objective} = \min (\frac{\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})}{\pi_{\theta_{old}}(o_t^{(i)} |q,o_{<t}^{(i)})}, 1+\epsilon) A^{(i)}
$$

由于 $A^{(i)}>0$，动作 $o_t^{(i)}$ 在 $\pi_\theta$ 下的概率 $\pi_\theta (o_t^{(i)}|q, o_{<t}^{(i)})$ 增大时，目标值也会增大。取最小值会限制目标值的增幅，因此继续大幅偏离旧策略 $\pi_{\theta_{old}}$ 不会进一步提高目标值。

类似地，当优势为负时，模型会尝试降低 $\pi_\theta(o_t^{(i)}|q,o_{<t}^{(i)})$。当其低于 $(1-\epsilon)\pi_{\theta_{old}}(o_t^{(i)}|q,o_{<t}^{(i)})$ 后，继续降低也不会进一步改善目标值。

### 5.2 实现

了解 GRPO 的训练流程和目标函数后，下面逐步实现各个组件。

**计算优势（组归一化奖励）**。首先计算一批采样轨迹中每个样例的优势，也就是组归一化奖励。我们将考虑两种做法，一种来自公式 28，另一种是近期提出的简化方法。

Dr. GRPO [Liu et al., 2025] 指出，除以 $\text{std}(r^{(1)}, r^{(2)}, \cdots, r^{(G)})$ 会给组内答案正确性差异较小的题目更高的权重，这可能带来偏差。作者提出省去除以标准差的步骤，按下式计算。

$$
A^{(i)} = r^{(i)} - \text{mean}(r^{(1)},r^{(2)},\cdots, r^{(G)}).
$$

两种变体都要实现，后续会比较它们的表现。

> **问题 3：组归一化**
>
> **交付内容**为 `compute_group_normalized_rewards` 函数。它应计算每条采样回复的原始奖励，在组内进行归一化，并同时返回归一化后的奖励、原始奖励和有用的元数据。
>
> **测试**。运行 `pytest tests/test_grpo.py::test_compute_group_normalized_rewards_normalize_by_std` 和 `pytest tests/test_grpo.py::test_compute_group_normalized_rewards_no_normalize_by_std` 验证实现。
>
> 建议使用以下接口。
>
> ```python
> def compute_group_normalized_rewards(
> 	reward_fn,
>     rollout_responses,
>     repeated_ground_truths,
>     group_size,
>     advantage_eps,
>     normalized_by_std,
> ):
>     """
>         参数：
>         reward_fn: Callable[[str, str], dict[str, float]]。将采样回复与标准答案对照评分，返回一个字典，包含 "reward"、"format_reward" 和 "answer_reward"。
>         rollout_responses: list[str]。策略生成的采样回复，共 rollout_batch_size = n_prompts_per_rollout_batch * group_size 条。
>         repeated_ground_truths: list[str]。每道题的标准答案重复 group_size 次，因此列表长度为 rollout_batch_size。
>         group_size: int。每道题（每组）的回复数。
>         advantage_eps: float。防止归一化时除以零的小常数。
>         normalized_by_std: bool。为 True 时除以组内标准差，否则只减去组内均值。
>         返回值：
>         tuple[torch.Tensor, torch.Tensor, dict[str, float]]。
>             advantages：形状为 (rollout_batch_size,)，表示每条采样回复的组归一化奖励。
>             raw_rewards：形状为 (rollout_batch_size,)，表示每条采样回复的原始奖励。
>             metadata：需要记录的其他统计量，例如奖励的均值、标准差、最大值和最小值。
>     """
> ```

**朴素策略梯度损失**。接下来实现几种计算损失的方法。

这些训练目标的数值只用于优化。强化学习的评估应跟踪训练集和验证集上的回报等指标。

先实现朴素策略梯度损失，将优势乘以动作的对数概率后取负。给定问题 $q$、回复 $o$ 和回复中的 token $o_t$，逐 token 的朴素策略梯度损失如下。

$$
-A_t\cdot \log p_\theta(o_t|q,o_{<t}).
$$

> **问题 4：朴素策略梯度**
>
> **交付内容**为 `compute_naive_policy_gradient_loss` 函数，使用原始奖励或预先计算的优势来计算逐 token 的策略梯度损失。
>
> **测试**。运行 `pytest tests/test_grpo.py::test_compute_naive_policy_gradient_loss` 验证实现。
>
> 建议使用以下接口。
>
> ```python
> def compute_naive_policy_gradient_loss(
>     raw_rewards_or_advantages: torch.Tensor,
>     policy_log_probs: torch.Tensor,
> ) -> torch.Tensor:
>     """
>     使用原始奖励或预先计算、已经归一化的优势，
>     计算逐 token 的策略梯度损失。
> 
>     参数：
>         raw_rewards_or_advantages (torch.Tensor):
>             形状为 (batch_size, 1) 的张量。
>             每条采样回复对应一个标量奖励或优势。
>         policy_log_probs (torch.Tensor):
>             形状为 (batch_size, sequence_length) 的张量，
>             包含每个生成 token 的对数概率。
> 
>     返回值：
>         torch.Tensor:
>             形状为 (batch_size, sequence_length) 的张量，
>             包含逐 token 的策略梯度损失。训练时可沿批次和序列
>             维度聚合这些损失。
> 
>     说明：
>         先将 raw_rewards_or_advantages 沿 sequence_length 维度广播，
>         再计算损失。
>     """
> ```

**GRPO-Clip 损失**。接下来实现带裁剪机制的 GRPO 损失。


逐 token 的 GRPO-Clip 损失如下。

$$
-\min(\frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\text{old}}(o_t \mid q, o_{<t})}A_t, clip(\frac{\pi_\theta(o_t \mid q, o_{<t})}{\pi_{\text{old}}(o_t \mid q, o_{<t})},1-\epsilon, 1+\epsilon)A_t).
$$

> **问题 5：GRPO-Clip 损失**
>
> **交付内容**为 `compute_grpo_clip_loss` 函数，用于计算逐 token 的 GRPO-Clip 损失。
>
> **测试**。运行 `pytest tests/test_grpo.py::test_compute_grpo_clip_loss_large_cliprange` 和 `pytest tests/test_grpo.py::test_compute_grpo_clip_loss_small_cliprange` 验证实现。
>
> 建议使用以下接口。
>
> ```python
> def compute_grpo_clip_loss(
>     advantages: torch.Tensor,
>     policy_log_probs: torch.Tensor,
>     old_log_probs: torch.Tensor,
>     cliprange: float,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     计算逐 token 的 GRPO-Clip 损失。
> 
>     参数：
>         advantages (torch.Tensor):
>             形状为 (batch_size, 1)，包含每个样例的优势 A。
>         policy_log_probs (torch.Tensor):
>             形状为 (batch_size, sequence_length)，包含正在训练的
>             策略给出的逐 token 对数概率。
>         old_log_probs (torch.Tensor):
>             形状为 (batch_size, sequence_length)，包含旧策略
>             给出的逐 token 对数概率。
>         cliprange (float):
>             裁剪参数 ε，例如 0.2。
> 
>     返回值：
>         tuple[torch.Tensor, dict[str, torch.Tensor]]:
>             loss:
>                 形状为 (batch_size, sequence_length) 的张量，
>                 包含裁剪后的逐 token 损失。
>             metadata:
>                 字典，包含希望记录的统计量。建议记录每个 token
>                 是否被裁剪，即 min 函数右侧的裁剪后策略梯度项
>                 是否小于左侧的项。
>
> 
>     说明：
>         沿 sequence_length 维度广播 advantages。
>     """
> ```

**策略梯度损失的封装函数**。消融实验将比较三种策略梯度损失。

(a) `no_baseline` 为不使用基线的朴素策略梯度损失，优势直接取原始奖励 $A=R(q,o)$。

(b) `reinforce_with_baseline` 也是朴素策略梯度损失，优势取组归一化后的奖励。设 $\bar r$ 为 `compute_group_normalized_rewards` 返回的组归一化奖励（可选择是否除以组内标准差），则 $A=\bar{r}$。

(c) `grpo_clip` 对应 GRPO-Clip 损失。

实现一个封装函数，便于在这三种策略梯度损失之间切换。

> **问题 6：封装策略梯度损失**
>
> **交付内容**为 `compute_policy_gradient_loss`。该函数应调用与损失类型对应的实现（`no_baseline`、`reinforce_with_baseline` 或 `grpo_clip`），并返回逐 token 的损失及辅助统计量。
>
> **测试**。运行 `pytest tests/test_grpo.py::test_compute_policy_gradient_loss_no_baseline`、`pytest tests/test_grpo.py::test_compute_policy_gradient_loss_reinforce_with_baseline` 和 `pytest tests/test_grpo.py::test_compute_policy_gradient_loss_grpo_clip` 验证实现。
>
> 建议使用以下接口。
>
> ```python
> def compute_policy_gradient_loss(
>     policy_log_probs: torch.Tensor,
>     loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
>     raw_rewards: torch.Tensor | None = None,
>     advantages: torch.Tensor | None = None,
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     选择并计算指定的策略梯度损失。
> 
>     参数：
>         policy_log_probs (torch.Tensor):
>             形状为 (batch_size, sequence_length)，包含正在训练的
>             策略给出的逐 token 对数概率。
>         loss_type (Literal):
>             可选 "no_baseline"、"reinforce_with_baseline" 或 "grpo_clip"。
>         raw_rewards (torch.Tensor | None):
>             loss_type == "no_baseline" 时必需，形状为 (batch_size, 1)。
>         advantages (torch.Tensor | None):
>             "reinforce_with_baseline" 和 "grpo_clip" 需要此参数，
>             形状为 (batch_size, 1)。
>         old_log_probs (torch.Tensor | None):
>             "grpo_clip" 需要此参数，形状为 (batch_size, sequence_length)。
>         cliprange (float | None):
>             "grpo_clip" 需要此参数，为用于裁剪的标量 ε。
> 
>     返回值：
>         tuple[torch.Tensor, dict[str, torch.Tensor]]:
>             loss:
>                 形状为 (batch_size, sequence_length) 的逐 token 损失张量。
>             metadata:
>                 由底层函数返回的统计量字典，例如 GRPO-Clip 的
>                 裁剪比例。
> 
>     说明：
>         按损失类型调用 compute_naive_policy_gradient_loss 或
>         compute_grpo_clip_loss。
>         检查参数，确保传入所需的张量和值。
>         将返回的元数据汇总到一个字典中。
>     """
> 
> ```

**掩码均值**。到目前为止，我们已经能计算优势、对数概率和逐 token 的损失，以及逐 token 熵、裁剪比例等统计量。为了把形状为 `(batch_size, sequence_length)` 的逐 token 损失张量聚合成一个向量（每个样例一个标量损失），沿序列维度求均值，只计入回复对应的位置，即 `mask[i, j] = 1` 的 token 位置。

按序列长度归一化是大语言模型强化学习中的常见做法，实际效果取决于训练设置。本节先实现常用的 **`masked_mean`**，后面再评估其他做法。该函数允许指定求均值的维度。若 `dim is None`，则对掩码选中的所有元素一起求均值。这样也便于计算逐 token 熵、裁剪比例等指标的平均值。

> **问题 7：掩码均值**
>
> **交付内容**为 `masked_mean` 函数，用布尔掩码选出张量元素并求均值。
>
> **测试**。运行 `pytest tests/test_grpo.py -k masked_mean` 验证实现，其中包括对不同维度求均值的测试。
>
> 建议使用以下接口。
>
> ```python
> def masked_mean(
>     tensor: torch.Tensor,
>     mask: torch.Tensor,
>     dim: int | None = None,
> ) -> torch.Tensor:
>     """
>     沿给定维度计算 tensor 的均值，
>     只计入 mask == 1 的位置。
> 
>     参数：
>         tensor (torch.Tensor):
>             待求均值的数据。
>         mask (torch.Tensor):
>             形状与 tensor 一致，值为 1 的位置参与求均值。
>         dim (int | None):
>             求均值所用的维度。若为 None，则对掩码选中的
>             所有元素求均值。
> 
>     返回值：
>         torch.Tensor:
>             掩码均值，输出形状遵循 tensor.mean(dim) 的规则。
>     """
> ```

**GRPO 的微批次训练步骤**。现在可以实现单个微批次（microbatch）的训练步骤。如果 `gradient_accumulation_steps > 1`，处理一个训练小批次（minibatch）时会依次处理多个微批次。

给定原始奖励或优势，以及对数概率，先计算逐 token 的损失，再用 `masked_mean` 将每个样例的损失聚合为一个标量。接着沿批次维度求均值，按梯度累积步数缩放损失，最后进行反向传播。

> **问题 8：微批次训练步骤**
>
> **交付内容**为一次 GRPO 微批次更新，包括计算策略梯度损失、用掩码求均值，以及缩放梯度。
>
> **测试**。运行 `pytest tests/test_grpo.py::test_grpo_microbatch_train_step_grpo_clip` 和 `pytest tests/test_grpo.py::test_grpo_microbatch_train_step_grpo_clip_10_steps` 验证实现。
>
> ```python
> def grpo_microbatch_train_step(
>     policy_log_probs: torch.Tensor,
>     response_mask: torch.Tensor,
>     gradient_accumulation_steps: int,
>     loss_type: Literal["no_baseline", "reinforce_with_baseline", "grpo_clip"],
>     raw_rewards: torch.Tensor | None = None,
>     advantages: torch.Tensor | None = None,
>     old_log_probs: torch.Tensor | None = None,
>     cliprange: float | None = None,
> ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
>     """
>     对一个微批次执行前向计算和反向传播。
> 
>     参数：
>         policy_log_probs (batch_size, sequence_length):
>             正在训练的策略给出的逐 token 对数概率。
>         response_mask (batch_size, sequence_length):
>             回复 token 的位置为 1，提示词或填充位置为 0。
>         gradient_accumulation_steps:
>             每次优化器更新所累积的微批次数。
>         loss_type:
>             可选 "no_baseline"、"reinforce_with_baseline" 或 "grpo_clip"。
>         raw_rewards:
>             loss_type == "no_baseline" 时需要，形状为 (batch_size, 1)。
>         advantages:
>             loss_type != "no_baseline" 时需要，形状为 (batch_size, 1)。
>         old_log_probs:
>             GRPO-Clip 需要此参数，形状为 (batch_size, sequence_length)。
>         cliprange:
>             GRPO-Clip 的裁剪参数 c。
> 
>     返回值：
>         (loss, metadata)
>         loss:
>             标量张量，表示按梯度累积步数缩放后的微批次损失。
>             返回这一数值以便记录。
>         metadata:
>             字典，包含底层损失函数返回的元数据和需要记录的
>             其他统计量。
>     """
> ```
>
> - 在此函数中调用 `loss.backward()`，并根据梯度累积步数缩放损失。

**整合各组件，搭建 GRPO 训练循环**。接下来把各组件整合为完整的 GRPO 训练循环。下面给出一组初始超参数。实现正确时，使用这些参数应能看到合理的训练结果。

```python
# 如果 GPU 显存较小，请减小批次大小。
n_grpo_steps: int = 200
learning_rate: float = 1e-5
advantage_eps: float = 1e-6 
rollout_batch_size: int = 256 
group_size: int = 8 
sampling_temperature: float = 1.0 
sampling_min_tokens: int = 4 # 和 Expert Iteration 一样，避免生成空回复。
sampling_max_tokens: int = 1024 
epochs_per_rollout_batch: int = 1 # 同策略训练。
train_batch_size: int = 256 # 同策略训练。
gradient_accumulation_steps: int = 128 # 微批次大小为 2。
gpu_memory_utilization: float = 0.85 
loss_type: Literal[ "no_baseline", "reinforce_with_baseline", "grpo_clip", ] = "reinforce_with_baseline" use_std_normalization: bool = True 
optimizer = torch.optim.AdamW( 
    policy.parameters(), 
    lr=learning_rate, 
    weight_decay=0.0, 
    betas=(0.9, 0.95), 
) 
```

这些默认超参数对应同策略训练，即每批采样轨迹只做一次梯度更新。具体而言，`train_batch_size` 等于 `rollout_batch_size`，`epochs_per_rollout_batch` 等于 1。

下面的断言和常量可以帮你检查边界情况，并验证配置是否符合预期。

```python
assert train_batch_size % gradient_accumulation_steps == 0
micro_train_batch_size = train_batch_size // gradient_accumulation_steps
assert rollout_batch_size % group_size == 0
n_prompts_per_rollout_batch = rollout_batch_size // group_size
assert train_batch_size >= group_size
n_microbatches_per_rollout_batch = rollout_batch_size // micro_train_batch_size
```

**补充提示**

- 使用 `r1_zero` 提示词。
- 将 vLLM 配置为在遇到**第二个**答案结束标签 `</answer>` 时停止生成，与之前的实验相同。
- 使用 **Typer** 解析命令行参数。
- 启用梯度裁剪，将**裁剪值设为 1.0**。
- 定期记录**验证奖励**，例如每 5 至 10 步记录一次。
- 比较超参数时，至少用 **1024 个验证样例**进行评估，因为思维链（CoT）和强化学习的评估结果可能波动较大。
- 按照本作业的损失实现，**GRPO-Clip 只用于离策略训练**，因为它需要旧策略的对数概率。

- 对同一批采样轨迹进行多轮梯度更新时，**只计算一次旧策略的对数概率**，后续各轮复用。
- **旧策略的对数概率无需参与求导**。
- 记录**裁剪比例**，用于分析离策略训练。

- 每次优化器更新时记录以下指标。

  - 损失

  - 梯度范数

  - token 熵

  - 裁剪比例（仅限离策略训练）
  - 训练奖励
    - 总奖励
    - 格式奖励
    - 答案奖励

  - 其他有助于调试的指标

> **问题 8：GRPO 训练循环**
  >
> **交付内容**为完整的 GRPO 训练循环。在 MATH 上开始训练策略，确认验证奖励逐步提高，采样得到的回复也符合预期。绘制验证奖励随训练步数变化的曲线，并给出训练不同阶段的几条采样示例。

## 6. GRPO 实验

现在可以使用 GRPO 训练循环试验不同的超参数和算法变体。每项实验需要 2 块 GPU，一块运行 vLLM，另一块训练策略模型。

**提前结束实验**。如果在 GRPO 训练达到 200 步前，就看到不同超参数配置的表现有明显差异，例如某个配置发散或表现明显较差，可以提前结束该实验，为后续实验节省时间和算力。下面的 GPU 小时数为粗略估计。

> **问题 9：调整学习率（2 分，6 个 H100 GPU 小时）**
>
> - 从上述建议的超参数出发，扫描多个学习率，并报告最终的验证集答案奖励。如果优化过程发散，请注明。
> - 提交一个在 GSM8K 验证集上准确率至少达到 25% 的模型。
> - 用两句话简述其他已记录指标呈现的趋势。

后续实验可使用上述扫描中表现最好的学习率。

**基线的影响**。保留前面建议的超参数，学习率改用调优后的值。在同策略设置下比较以下两种损失。

- `no_baseline`
- `reinforce_with_baseline`

默认超参数中，`use_std_normalization` 为 `True`。

> **问题 10：基线的影响（2 分，2 个 H100 GPU 小时）**
>
> - 分别使用 `reinforce_with_baseline` 和 `no_baseline` 训练一个策略。
> - 提供两种损失对应的验证奖励曲线。
> - 用两句话简述其他已记录指标呈现的趋势。

接下来的几项实验使用上述实验中表现最好的损失类型。

------

**长度归一化**。实现 `masked_mean` 时提到过，按序列长度对损失取平均并非必需，有些情况下也不合适。损失的聚合方式是一项重要的超参数选择，会影响训练时如何把回报归因给策略采取的各个动作。

用 Lambert [2024] 的例子来说明。GRPO 训练步骤首先计算逐 token 的策略梯度损失，这里暂时忽略裁剪。

```python
advantages # (batch_size, 1)
per_token_probability_ratios # (batch_size, sequence_length)
per_token_loss = -advantages * per_token_probability_ratios
```

上面的计算把优势沿序列维度广播。接下来比较两种聚合逐 token 损失的方法。

- 使用已实现的 `masked_mean`，对每个序列中掩码选中的 token 求均值。
- 对每个序列中掩码选中的 token 求和，再除以一个固定的标量。`masked_normalize` 在 `constant_normalizer != 1.0` 时支持此做法 [Liu 等，2025；Yu 等，2025]。

考虑一个批次大小为 2 的例子，第一个回复有 4 个 token，第二个回复有 7 个 token。用它来观察两种归一化方法对梯度的影响。

```python
from your_utils import masked_mean, masked_normalize
ratio = torch.tensor([ [1, 1, 1, 1, 1, 1, 1,], [1, 1, 1, 1, 1, 1, 1,], ], requires_grad=True)
advs = torch.tensor([ [2, 2, 2, 2, 2, 2, 2,], [2, 2, 2, 2, 2, 2, 2,], ])
masks = torch.tensor([ 
    # 第 1 条回复有 4 个 token。
    [1, 1, 1, 1, 0, 0, 0,], 
    # 第 2 条回复有 7 个 token。
    [1, 1, 1, 1, 1, 1, 1,], 
])
# 分别使用两种方法归一化。
max_gen_len = 7 
masked_mean_result = masked_mean(ratio * advs, masks, dim=1) 
masked_normalize_result = masked_normalize( ratio * advs, masks, dim=1, constant_normalizer=max_gen_len)
print("masked_mean", masked_mean_result) 
print("masked_normalize", masked_normalize_result)
# masked_mean tensor([2., 2.], grad_fn=<DivBackward0>) 
# masked_normalize tensor([1.1429, 2.0000], grad_fn=<DivBackward0>)
masked_mean_result.mean().backward() 
print("ratio.grad", ratio.grad) 
# ratio.grad:
# tensor([[0.2500, 0.2500, 0.2500, 0.2500, 0.0000, 0.0000, 0.0000], 
# [0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429]]) 
ratio.grad.zero_()
masked_normalize_result.mean().backward() 
print("ratio.grad", ratio.grad) 
# ratio.grad: 
# tensor([[0.1429, 0.1429, 0.1429, 0.1429, 0.0000, 0.0000, 0.0000], 
# [0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429, 0.1429]])

```

> **问题 11：思考长度归一化（1 分）**
>
> - 先进行理论比较。两种方法各有什么优缺点？在什么设置或例子中，其中一种方法可能更合适？

> **问题 12：长度归一化的影响（2 分，2 个 H100 GPU 小时）**
>
> - 分别使用 `masked_mean` 和 `masked_normalize` 进行完整的 GRPO 训练。报告验证集答案奖励曲线，讨论实验结果，并说明其他指标是否出现了明显的变化趋势。
> - **提示**。可以观察梯度范数等与训练稳定性有关的指标。

后续实验采用表现更好的长度归一化方法。

**按组内标准差归一化**。回顾 `compute_group_normalized_rewards` 的标准实现（基于 Shao 等 [2024] 和 DeepSeek-AI 等 [2025]），其中用组内标准差做归一化。Liu 等 [2025] 指出，除以组内标准差可能给训练引入偏差。组内标准差较低的题目，例如奖励几乎全为 1 的过易题或奖励几乎全为 0 的过难题，会获得更高的权重。

Liu 等 [2025] 建议去掉按标准差归一化的步骤。前面的实现已经支持这种做法。

> **问题 13：标准差归一化的影响（2 分，2 个 H100 GPU 小时）**
>
> - 比较 `use_std_normalization == True` 和 `use_std_normalization == False` 时的表现。报告验证集答案奖励曲线，讨论实验结果，并说明其他指标是否出现了明显的变化趋势。
> - **提示**。可以观察梯度范数等与训练稳定性有关的指标。

后续实验采用表现更好的组归一化方法。

**同策略与离策略训练**。目前试过的超参数都对应同策略训练。每批采样轨迹只进行一次梯度更新，因此使用的梯度估计基本等同于策略梯度的理论近似 $\tilde{g}$，差别来自前面提到的长度归一化和优势归一化的选择。

这种做法有理论依据，训练也较稳定，但效率较低。生成采样轨迹需要策略逐步生成回复，速度较慢，是 GRPO 的主要开销。每批采样轨迹只做一次梯度更新，可能不足以明显改变策略行为。

接下来尝试离策略训练，对每批采样轨迹进行多次梯度更新，甚至训练多轮。

> **问题 14：实现离策略 GRPO**
>
> - **交付内容**为离策略 GRPO 训练的实现。
>
>   如果上面的完整 GRPO 训练循环已经包含所需的功能，可直接复用。所需功能如下。
>
>   - 支持对每批采样轨迹进行多轮梯度更新。每批轨迹的训练轮数和优化器更新次数由 `rollout_batch_size`、`epochs_per_rollout_batch` 和 `train_batch_size` 控制。
>   - 修改主训练循环，在每批轨迹生成完成后、内层梯度更新循环开始前，用策略计算回复的对数概率，保存为 `old_log_probs`。
>   - 建议使用 `torch.inference_mode()`。
>   - 使用 `"GRPO-Clip"` 损失类型。

现在可以用每批采样轨迹的训练轮数和优化器更新次数来控制训练偏离同策略设置的程度。

> **问题 15：扫描离策略 GRPO 的超参数（4 分，12 个 H100 GPU 小时）**
>
> - 固定 `rollout_batch_size = 256`，为 `epochs_per_rollout_batch` 和 `train_batch_size` 选择搜索范围。先用较少的 GRPO 步数（$\le 50$）做广泛扫描，大致了解不同配置的表现，再缩小搜索范围，用 200 步做更有针对性的扫描。在简短的实验日志中说明选择这些范围的原因。
>
>   与 `epochs_per_rollout_batch = 1`、`train_batch_size = 256` 的同策略实验比较，分别绘制以验证步数和实际耗时为横轴的曲线。
>
>   报告验证集答案奖励曲线并讨论结果，也说明熵、回复长度等其他指标是否有明显趋势。比较本实验训练期间的模型回复熵与 EI 实验中观察到的回复熵。
>
> - **提示**。需要调整 `gradient_accumulation_steps`，使显存占用维持在同一水平。

**离策略训练中的裁剪消融**。对同一批采样轨迹进行多次梯度更新时，GRPO-Clip 中的裁剪用于限制新策略偏离旧策略的幅度。接下来移除离策略训练中的裁剪，检验这一机制的作用。逐 token 的损失如下。

$$
-\frac{\pi_\theta(o_t|q,o_{<t})}{\pi_{\theta_{old}}(o_t|q,o_{<t})}A_t.
$$

> **问题（grpo_off_policy_clip_ablation）：离策略 GRPO-Clip 裁剪消融（2 分，2 个 H100 GPU 小时）**
>
> - 将不带裁剪的逐 token 损失实现为新的损失类型 `"GRPO-No-Clip"`。沿用上一题表现最好的离策略超参数，用无裁剪损失运行实验。报告验证集答案奖励曲线，并与 GRPO-Clip 的结果比较，同时说明熵、回复长度、梯度范数等指标是否出现明显趋势。

**提示词的影响**。最后一项消融实验考察提示词的作用。强化学习使用的提示词可能显著影响模型表现，具体效果取决于模型的预训练方式。本实验用 `data/question_only.prompt` 中的极简提示词替换 `data/r1_zero.prompt` 中的 `R1-Zero` 提示词。

```
{question}
```

训练和验证均使用这个提示词，并将二者的奖励函数一并改为 `drgrpo_grader.py` 中的 `question_only_reward_fn`。

> **问题 16：提示词消融（2 分，2 个 H100 GPU 小时）**
>
> - 报告 R1-Zero 提示词和仅包含题目的提示词各自对应的验证集答案奖励曲线。比较各项指标，包括熵、回复长度和梯度范数等出现明显趋势的指标，并尝试解释结果。

## 7. 用大语言模型开展科学发现：接吻数挑战

前面几节用已知标准答案的任务训练模型，例如有确定答案的数学题。最后一节是开放题，你将用语言模型尝试一项更具挑战性的任务：**科学发现**。目标是为一个最优解尚未知晓的著名数学问题找到新的*下界*。

### 7.1 问题：11 维空间中的接吻数

在 $d$ 维空间中，**接吻数** $\tau_d$ 是能同时与同一个中心单位球相切、且彼此不重叠的单位球的最大数量。求 $\tau_d$ 的精确值非常困难。目前只有 $d = 1, 2, 3, 4, 8, 24$ 时的精确值已知。$d=11$ 时的精确值未知，已知范围为 $595 \le \tau_{11} \le 870$。

你的任务是用大语言模型找到一个尽可能大的向量集合，从而给出 $\tau_{11}$ 的有力下界。

### 7.2 任务：构造一个可验证的向量集合

在 $\mathbb{R}^{11}$ 中构造一个整向量集合 $C$（即 $C \subset \mathbb{Z}^{11}$），要求 $0 \notin C$，并满足下列条件。

$$
\min_{x \neq y \in C} \|x - y\| \geq \max_{x \in C} \|x\|
$$

若该条件成立，可以证明，以 $\{2x/\|x\| : x \in C\}$ 中各点为球心的单位球构成一个有效的相切构型。因此，你就建立了下界 $\tau_{11} \geq |C|$。

**你的得分为 $|C|$，即集合中的向量数。**

### 7.3 资源与评估

作业提供以下资源。

1. **免费 API 额度**。你将获得 **Qwen3-32B** 的免费 API 额度。建议使用这个能力较强的模型，也可以使用任何你能访问的其他模型。作业方不报销 API 费用，建议尽量用成本低的模型取得好结果，避免在这项任务上花费太多。

2. **起始程序**。`data/kissing_number/program.py` 中有一个简单的起始程序，用于输出一组向量。你需要修改这个文件。

3. **验证器**。`data/kissing_number/evaluator.py` 中提供了验证脚本，可以在终端中运行。

   ```bash
   python data/kissing_number/evaluator.py data/kissing_number/program.py
   ```

   验证器会在沙箱中运行你的 `program.py`，提取向量集合 $C$，检查它是否满足条件，并输出 `num_points`（$|C|$）、`dimension`（必须为 11）和 `validity`（满足条件时为 1.0，否则为 0.0）等指标。只有当 `validity` 为 1.0 时，才将 `num_points` 计为得分。

### 7.4 建议方法

这是一道开放题，可以采用任意方法。下面的建议来自本作业所用的技术和近期研究。

#### 1. 基线方法：直接提问

可以先直接请模型（例如 Qwen3-32B）解题。

> **提示词示例**。我需要找到一个 11 维整向量集合 $C$，使得 $0$ 不在 $C$ 中，且 $\min_{x \neq y \in C} \|x - y\| \geq \max_{x \in C} \|x\|$。我的得分等于 $C$ 中的向量数。请写一个 Python 程序，把满足条件的向量列表定义为全局变量 `points`。

用验证器检查模型的输出。结果可能无法通过验证，或者得分很低。

#### 2. 用智能体循环改进

将验证器用作智能体循环中的工具，做法类似论文 [arXiv:2507.15855] 中的方法。

- **第 1 步，生成**。提示大语言模型生成一个 Python 脚本，其中包含候选向量集合 `points`。

- **第 2 步，验证**。运行 `evaluator.py` 并查看反馈。

- **第 3 步，反复改进**。

  - **验证失败（`validity: 0.0`）**。验证器会给出具体错误，例如 `Minimum squared distance 36 < maximum squared norm 40`。把错误信息原样复制到下一轮提示词中。

    > **提示词示例**。你上一次的方案验证失败，错误为 `Minimum squared distance 36 < maximum squared norm 40`。这说明向量集合违反了约束。请分析上一组向量，再给出一个修正后满足条件的集合。

  - **验证成功（`validity: 1.0`）**。你已经得到了一个有效的下界，接着尝试提高它。

    > **提示词示例**。你上一次给出的向量集合通过了验证，得分为 [你的得分]。你能在满足约束的前提下向集合中加入更多向量吗？例如，能否找出一个新向量 `z`，其范数不超过当前集合的最大范数，且它到集合中每个向量的距离都至少等于该最大范数？

重复这一循环，借助对话历史保留前面有效的做法，并从失败中找出可改进的地方。这是一种由验证器反馈引导的手动搜索。

#### 3. 使用验证器进行 Best-of-N

可以借用第 3.3 节的 Best@N 思路。

1. 让大语言模型生成 $N$ 个不同的程序或向量集合，例如提高采样温度，或更换初始提示词。
2. 对所有 $N$ 个候选结果运行 `evaluator.py`。
3. 在 `validity: 1.0` 的候选结果中，选出 `num_points` 最大的一个。

这种方法在推理时用验证结果作为选择依据，从而挑出得分最高的有效候选。

#### 4. 混合方法

Best-of-N 可以与其他任意方法结合使用。

> **问题 17：接吻数挑战（10 分）**
>
> **交付内容**
>
> 1. **`program.py`**。把最终表现最好的 Python 脚本放在 `data/kissing_number/program.py`。脚本必须能由 `evaluator.py` 运行，并输出你的最佳向量集合 $C$。
> 2. **`conversation_log.json`**。以 JSON 字典保存你与所用大语言模型的完整对话记录。这是必交材料，用来展示你的工作过程和你如何用模型进行探索。
> 3. **`report.md`**。撰写 1 至 2 页报告，涵盖以下内容。
>    - **方法**。你使用了哪些方法？例如，用 Qwen3-32B 进行迭代改进，或用验证器做 Best@N。
>    - **过程**。描述实验的进展，包括最初得分和最终得分，并展示 1 至 2 个带来突破或有代表性失败的提示词示例。
>    - **最终结果**。给出 $d=11$ 时的最终得分 $|C|$。
>    - **反思**。你学到了什么？策略中最有效的是哪一部分？
>
> **评分**。这是一道开放题。评分依据包括报告和对话记录所体现的投入、创造性和严谨性，以及最终得分 $|C|$。通过验证、得分 $|C| > 11$ 且报告清楚的提交可获得较好的成绩。特别出色的结果会获得加分。
