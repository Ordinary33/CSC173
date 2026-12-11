# Ask, Verify, Teach: Deep RL
Pair number: ·  Partner 1: Joshua Ray Haganasm 2023-0044, ChatGPT ·  Partner 2: Husnie R. Baddie, 2023-0348, Gemini 

## Warm-up (each partner, before comparing)
Partner 1:
W1. It gets a reward
W2. γ ≈ 0.56
W3. Next a cliff, there will be a higher chance that I would slip through a longer path.

Partner 2: 
W1 The agent gets a reward or a penalty after it takes an action in the simulated environment. 
W2 0.8 
W3 Walk next to a cliff, since taking alonger path would risk slipping.

## Station A (Partner 1)

Explore: A1 … A2 … A3 …
Verify: (each checkable AI answer, ✅/❌ and why)
Summary (3 bullets):
Quiz question for Partner 2 (answer at the bottom of this file):

### Explore

--- 
A1. It reached the trophy first at episode 8. It reached the trophy in 10 of the last 10 at episode 32. It took 16 steps.
A2. S₀, A₀, R₁, S₁, A₁, R₂, S₂, A₂, R₃, S₃, A₃, R₄, S₄, A₄, R₅, S₅
A3. It switches from Feast later to Snack now at γ of 0.83.
at γ = 0.8
G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.134 = 1.34
The agent prefers Snack now → short-sighted
at γ = 0.9
G(snack) = 2 × γ⁰ = 2.00
G(feast) = 10 × γ⁹ = 10 × 0.387 = 3.87
The agent prefers Feast later → far-sighted

---
### Verify

**1. G₀ Calculation**

I independently checked the AI's calculations using a calculator. Each discounted reward term was correct, and their sum was 11.511.

Result: ✅ Verified.

**2. Discount Factor (γ)**

I compared the AI's explanation with Slide 8. The demonstration supports the explanation that a lower γ places less importance on future rewards, while a higher γ gives more consideration to future rewards.

Result: ✅ Verified (after checking Slide 8).

**3. Trial and Error**

I observed the robot in Slide 5. Initially, it struggled to reach the trophy, but after more episodes, it became more consistent at reaching the goal. This supports the AI's explanation of trial and error in reinforcement learning.

Result: ✅ Consistent (after checking Slide 5).

### Summary

- **Learning through trial and error:** Reinforcement learning allows an agent to learn through repeated interactions with its environment. The robot on Slide 5 gradually learns to reach the trophy more consistently through multiple episodes.
- **Rewards and return:** An agent receives rewards after performing actions. The return (G_t) represents the total discounted future rewards, where each future reward is multiplied by a power of the discount factor (\gamma).
- **Discount factor (γ):** The discount factor determines how much the agent values future rewards compared to immediate rewards. A lower γ makes immediate rewards more attractive, while a higher γ makes delayed rewards more valuable. In Slide 8, γ = 0.8 favors Snack now, while γ = 0.9 favors Feast later.

### Quiz Question for Partner 2

**Question:** In reinforcement learning, what is the purpose of the discount factor (γ), and how does changing γ from 0.8 to 0.9 affect the agent's decision between Snack now and Feast later in Slide 8?

## Station B (Partner 2)
Explore: 
B1 When setting to Deterministic right = 100. While for Stochastic: right = 145 up = 55. B2 When π is set to 0.5, the arrow points upwards and right, while setting it to 1.0 points both arrows to the right. B3 The value next to the trophy is '-1'. The value of the cell where the agent starts is -7. A value of -8 steps is the initial state.

Verify: 

**1. How many will be right?**

After prompting gemini about the simulation, gemini exactly said "around" 70. Which is correct, because when you sample 100 times at different runs, the count will fall around 70.

Result: ✅ Verified.

**2. Is it model-based or model-free?**

Gemini answered that the agent is model-free. Upon checking the definitions, I can verify that the answer is correct.

Result: ✅ Verified.

Summary (3 bullets):
* **$V^\pi(s)$ vs. $Q^\pi(s, a)$:** $V^\pi(s)$ gives the expected return of being in state $s$ averaged over policy $\pi$, whereas $Q^\pi(s, a)$ gives the expected return of taking a specific action $a$ in state $s$ before following policy $\pi$.
* **Model-Free vs. Model-Based Decision Making:** An agent with $Q(s, a)$ or a direct policy $\pi(a \mid s)$ acts model-free because it can pick or sample actions directly, whereas an agent with only $V(s)$ requires a model of the environment's transition probabilities $P(s', r \mid s, a)$ to figure out which action leads to higher-value next states.
* **Stochastic Policy Sampling:** A stochastic policy $\pi(a \mid s)$ defines probabilities over actions rather than a fixed choice, meaning $N$ samples (e.g., $N = 100$ with $\pi(\text{Right} \mid s_5) = 0.7$) yield an expected count of $N \cdot \pi(a \mid s) = 70$ while fluctuating slightly due to random sampling.

Quiz question for Partner 2 (answer at the bottom of this file):
**Question:** What is the difference of model-free RL and model-based RL?

## Station C (Partner 1)

### Explore
C1.  For **s₈** and **Right** 100 times, **87** went as intended, **13** slipped · average reward **8.70**. For **s₃** and try **Right** 100 times,  **91** went as intended, **9** slipped · average reward **-0.91**. It is because it went to a wall more times than it went to a reward. 
C2. Right is 0.90, Up is 0.50, Left is 0.50, and Down is -0.57.
C3. At γ = 0.9, slip 10%,  V(s₁) = 6.96 with right and down, V(s₅) = 8.68 with right and down, V(s₈) = 9.78 with right.  When **s₆ is a cliff** is ticked, V(s₃) = 4.67 with left arrow.

### Verify

**1. Q-values Comparison with C2**

I compared the AI's calculated Q-values with the values recorded from the Slide 18 demonstration.

The AI calculated:
- Right = 9.00
- Up = 0
- Left = 0
- Down = 0

However, the demonstration produced:
- Right = 9.00
- Up = 0.50
- Left = 0.50
- Down = -0.57

The AI correctly calculated the value of moving Right. However, it incorrectly calculated the other three actions because it failed to account for all possible stochastic transitions.

For Up and Left, it overlooked the 5% probability of slipping into the goal, which contributes an additional expected reward of +0.50. For Down, it failed to account for the negative reward of hitting the boundary and the possibility of slipping into the goal.

**Result: ❌ Partially incorrect.** The AI correctly calculated Right but made mistakes in its calculations for Up, Left, and Down.

**2. Cliff Explanation (C3)**

I compared the AI's explanation with the Slide 19 demonstration.

The AI explained that without the cliff, moving Down from s₃ is preferable because it leads toward the goal. However, when s₆ becomes a cliff, moving Down becomes dangerous because entering s₆ results in a -10 reward. Moving Left becomes the safer option.

In the demonstration, after enabling the cliff, V(s₃) became 4.67 and the optimal action changed to Left.

**Result: ✅ Consistent.** The AI's explanation agrees with the observed change in the optimal policy.

**3. Terminal State and Future Value (Slide 18)**

The AI explained that reaching s₉ gives an immediate reward of +10, but because s₉ is a terminal state, there are no additional future rewards to collect. Therefore, its continuation value in the Bellman calculation is 0.

This distinguishes the immediate reward for entering the goal from the future value after reaching it.

**Result: ✅ Conceptually correct.** The explanation is consistent with the terminal-state principle demonstrated in Slide 18.
### Summary

- **Stochastic transitions:** Actions do not always produce the intended movement because there is a 10% chance of slipping. The expected reward depends on all possible outcomes, including reaching the goal or hitting a wall.
- **Bellman equation and value iteration:** The value of a state depends on the expected rewards and discounted future values of its possible next states. This allows the agent to determine which actions provide the highest expected return.
- **Optimal policy and cliffs:** The best action can change when the environment changes. In our demonstration, making s₆ a cliff caused the optimal action at s₃ to change from Down to Left because avoiding the -10 cliff penalty became more valuable.
### Quiz Question for Partner 2

**Question:** In Grid World, why did the optimal action at s₃ change from Down to Left after s₆ was marked as a cliff? Explain how the -10 cliff penalty affects the agent's decision.

## Station D (Partner 2)
Explore: D1 Greedy policy: s₁ → Left · s₂ → Right · s₃ → tie (either) · s₄ → Left.  State s₃ is a tie. D2 Grid world 100×100: 10,000 states × 4 actions = 40,000 Q-values. Screen of 84×84 grey pixels (256 levels): 2567056 = ≈ 10^16,992 possible states. D3 The Value Network outputs a single number , while Policy Network outputs a softmax value for each action. D4 Algorithms PPO, DDPG, and SAC are type actor-critic.

Verify: 

**1. Possible states value of 84 x 84 pixels.**


Gemini calculated the value of possible states (84 x 84 pixels) which is $10^{16,992}$ in the slides but gemini rounded it up to $10^{16,993}$.

Result: ✅ Verified.

**2. Algorithms exlanation**

Gemini explained properly each algorithms clearly and it matches the table specifically the Key Advantages and Key Disadvantages columns in slide 26.

Result: ✅ Verified.

**3. Algorithm for zero-sum game.**

Gemini answered: PPO is the best suited algorithm for zero-sum games. After verifying from external resoruces from the internet, this answer is correct.

Result: ✅ Verified.

Summary (3 bullets):
* **Algorithm Trade-offs:** Value-based methods (DQN) require discrete actions to evaluate $\arg\max_a Q(s, a)$ and rely on Experience Replay and Target Networks for stability, whereas policy-based methods (REINFORCE) handle continuous/stochastic actions directly but suffer high variance from noisy full-episode returns ($G_t$).
* **State-Space Explosion:** An $84 \times 84$ grayscale image ($7,056$ pixels across $256$ levels) yields $256^{7,056} \approx \mathbf{10^{16,993}}$ possible states, making tabular $Q$-learning impossible and requiring deep neural network function approximation.
* **Zero-Sum Game Training:** PPO is best suited for zero-sum games because it learns unpredictable stochastic (mixed) policies to prevent opponent exploitation while its clipped objective stabilizes self-play against evolving opponents.

Quiz question for Partner 1 (answer at the bottom of this file):
**Question:** How do Deep Reinforcement Learning algorithms handle massive or continuous state spaces (such as raw pixel inputs) where traditional tabular lookup tables become infeasible?

## Teach-backs
For each station: the claim the listener checked, slide, ✅/❌, listener's initials; the quiz answer and whether it was right.


### **Station A — Partner 1 teaches Partner 2**
- **Claim checked:** A higher discount factor (γ) makes the agent value future rewards more compared to immediate rewards.
- **Slide:** 8
- **Result:** ✅
- **Listener initials:** HB

Quiz Answer:
The discount factor determines how much an agent values future rewards compared to immediate rewards. At γ = 0.8, the agent prefers Snack now because it values immediate rewards more. At γ = 0.9, it prefers Feast later because it gives more importance to future rewards.

Correct

### **Station B — Partner 2 teaches Partner 1**
- **Claim checked:** Model-free RL learns policies or action values directly from trial-and-error, while model-based RL learns or uses a predictive model of the environment's transition probabilities.
- **Slide:** 13
- **Result:** ✅
- **Listener initials:** JRH

Quiz Answer:
Model-free RL learns policies or action values ( 𝑄 ( 𝑠 , 𝑎 ) Q(s,a)) directly from trial-and-error experience without knowing the environment's rules, whereas model-based RL learns or uses a predictive model of the environment's transition probabilities ( 𝑃 ( 𝑠 ′ , 𝑟 ∣ 𝑠 , 𝑎 ) P(s ′ ,r∣s,a)) to plan ahead before acting.

Correct

### **Station C — Partner 1 teaches Partner 2**
- **Claim checked:** When state s₆ becomes a cliff, the optimal action at s₃ changes from Down to Left because entering the cliff gives a −10 penalty.
- **Slide:** 19
- **Result:** ✅
- **Listener initials:** HB

Quiz Answer: 
The optimal action changed because moving Down could lead to s₆, which now gives an immediate reward of -10 and terminates the episode. Moving Left became the safer option because it avoids the cliff and provides a higher expected return. Therefore, the agent chooses Left to maximize its expected reward.

Correct

### **Station D — Partner 2 teaches Partner 1**
- **Claim checked:** Deep Reinforcement Learning uses Deep Neural Networks that serve as non-linear function approximators for the Policy and Value functions.
- **Slide:** 24
- **Result:** ✅
- **Listener initials:** JRH

Quiz Answer: 
Deep Neural Networks serve as non-linear function approximators for the Policy and Value functions.

Correct

## Catch the AI

| Your prompt | What the AI said | Why it’s wrong (slide + numbers) |
|---|---|---|
| On Slide 8, if Feast pays +10 after nine steps and γ = 0.8, calculate its discounted value. Show the exponent. | It is $10(0.8)^{10} \approx 1.07$. | The slide’s example discounts Feast by nine steps: $10(0.8)^9 \approx 1.34$. The AI used one extra discount step, so its value is too low. |
| In the Grid World demo, if I try Right from s₈ 100 times, what average reward will I observe? | It will be exactly +9.00. | The long-run expected reward is about +9, but a 100-try sample varies. On Slide 16, one run had 93 intended moves and 7 slips, for an observed average of +9.30. |

## Exit ticket (each partner alone, no AI)
Partner 1: 

**E1.** Name the four things in the agent–environment loop, and say which one is the agent’s **only** learning signal.
the four things are state, action, reward, and next state. The reward is the only learning signal.

**E2.** With γ = 0.9, is +10 three steps from now worth more or less than +8 right now? Show the multiplication.

It is worth less. 
We calculate the discounted reward: $$G = 10(0.9)^3$$ $$G = 10(0.729) = 7.29$$
Since 7.29 < 8, receiving +10 three steps later is worth less than receiving +8 right now.

**E3.** In one sentence: why did the agent on slide 19 avoid walking past the cliff even though the path is shorter?

because the potential of getting the -10 penalty makes that shorter route riskier and it considers it less valuable than taking a safer route. 

**E4.** Why can’t we store a Q-table for an Atari game played from pixels, and what replaces it?

Because an Atari game played from pixels is large, instead we can use a neural network, Q-network in particular to approximate the Q-values from the pixel input, rather than storing a separate value for every possible state.

Partner 2: 

**E1.** Name the four things in the agent–environment loop, and say which one is the agent’s **only** learning signal.

Action, state, next state, and reward. The only signal for learning is the reward.

**E2.** With γ = 0.9, is +10 three steps from now worth more or less than +8 right now? Show the multiplication.

$$\gamma^3 \times 10 = 0.9 \times 0.9 \times 0.9 \times 10 = 0.729 \times 10 = 7.29$$

Because $7.29$ is less than $8$, $+10$ three steps from now is worth less than $+8$ right now.

**E3.** In one sentence: why did the agent on slide 19 avoid walking past the cliff even though the path is shorter?

The agent uses an on-policy algorithm that accounts for its own exploratory random moves  during training, so it takes the safer, longer path away from the cliff to avoid accidentally stepping off into the massive penalty which is 100.

**E4.** Why can’t we store a Q-table for an Atari game played from pixels, and what replaces it?

Raw pixel inputs create an impossibly large number of possible game screens that cannot fit in memory or be visited enough times to fill out a lookup table, so a Deep Q Network replaces the table with a convolutional neural network that generalizes across visually similar frames to estimate action values.


## Quiz answers

**Station A Quiz**
**Answer:**

The discount factor determines how much an agent values future rewards compared to immediate rewards. At γ = 0.8, the agent prefers Snack now because it values immediate rewards more. At γ = 0.9, it prefers Feast later because it gives more importance to future rewards.

Correct

**Station B Quiz**
**Answer:**

Model-free RL learns policies or action values ( 𝑄 ( 𝑠 , 𝑎 ) Q(s,a)) directly from trial-and-error experience without knowing the environment's rules, whereas model-based RL learns or uses a predictive model of the environment's transition probabilities ( 𝑃 ( 𝑠 ′ , 𝑟 ∣ 𝑠 , 𝑎 ) P(s ′ ,r∣s,a)) to plan ahead before acting.

Correct

**Station C Quiz**
**Answer:**
The optimal action changed because moving Down could lead to s₆, which now gives an immediate reward of -10 and terminates the episode. Moving Left became the safer option because it avoids the cliff and provides a higher expected return. Therefore, the agent chooses Left to maximize its expected reward.

Correct

**Station D Quiz**
**Answer:**

Deep Neural Networks serve as non-linear function approximators for the Policy and Value functions.

Correct
