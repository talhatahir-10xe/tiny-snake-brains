<!-- Title options (pick one):
  1. 124 bytes that win at Snake
  2. How small can a Snake AI be? 31 numbers and one good question
  3. Tiny Snake brains: how little does an AI need to master Snake?
-->
# 124 bytes that win at Snake

How small can a Snake AI be, and what does it actually need to know? I trained hundreds of tiny neural networks to find out. The smallest one that wins almost every game has just 31 numbers inside it.

You can [play against the models in your browser](index.html), and everything is in [the repo](https://github.com/talhatahir-10xe/tiny-snake-brains).

![The tiniest winner playing next to two simple strategies](../figures/F2_gameplay_n6.gif)

*Left: the 31 parameter network. Middle: a greedy player that always heads for the food. Right: a fixed loop through every cell. Same 6×6 game for all three. Greedy eats fastest but traps itself. The loop always wins but ignores the food. The tiny network follows its tail and wins.*

## The results in one minute

1. **A network with 31 parameters (124 bytes) wins 98% of games on a 6×6 board.** A plain linear model with 33 parameters wins 99.5%.
2. **The same 33 parameter model wins 97.5% on 8×8**, using the same 10 inputs picked on the small board.
3. **Two inputs matter most:** "is the food ahead?" and "if I go this way, can I still reach my own tail?". Every test I ran agreed on this, on both board sizes.
4. **That tail question is a shortcut, not a must.** Without it, a 150 parameter model still wins 96 to 98% of games. It just needs about eight times more training.
5. **The inputs most tutorials use are not enough.** Six yes/no inputs (danger and food direction) never get past 65% of the board, whatever the model size.
6. **Bigger networks were not smarter, just easier to train.** More neurons did not raise the best result. They raised the share of training runs that worked.
7. **People playing without time pressure fill about 76% of the board** and win about half their games, going by a published study. The 31 parameter network wins 98%.

## The setup

**The game.** Snake on a square board. I trained on 6×6 and 8×8. The snake starts with length 3. Each step it turns left, goes straight or turns right. Eating makes it one cell longer. It dies if it hits a wall or itself, or if it goes too long without eating. It wins when it fills the whole board.

**The brain.** A small neural network. Some numbers go in, three scores come out (left, straight, right), and the snake picks the highest. A *parameter* is one learned number inside the network. Each one takes 4 bytes, so 31 parameters is 124 bytes.

**The inputs.** The network never sees the board. It only gets a menu of up to 55 numbers, all measured from the snake's point of view:

| Group | Count | What they say |
|---|---|---|
| Danger | 3 | Would moving forward, left or right kill me right now? |
| Rays | 6 | How far to the wall and to my own body in each direction |
| Food | 6 | Where the food is, and which moves bring me closer |
| Free space | 3 | If I move this way, how much empty board can I still reach? |
| Tail | 6 | Where my tail is, and can I still reach it after each move? |
| Self | 4 | My length, how hungry I am, where I am |
| Local view | 24 | The 5×5 cells around my head: blocked or free |
| Decoys | 3 | Pure random noise |

Two of these need a note.

The **decoys** carry no information. Any fair test of which inputs matter should rank them last. If it doesn't, the test is broken.

The **free space** and **tail** checks run a flood fill: they spread out from a cell to see what the snake can still reach. That is a small search done *for* the network. So "the AI is tiny" is partly true only because the inputs did some thinking. I ran a whole set of experiments without these search inputs to see how much they matter.

**Scoring.** Every model plays the same 1,000 test games, never seen in training. I report *fill* (how much of the board the snake covered), *wins* (games where it filled the board) and sometimes *steps per food*.

**Training.** Mostly evolution strategies. Make 128 slightly changed copies of the network, let each play some games, and move the original toward the copies that did well. No gradients, just "try small changes and keep what works". It is a great fit for tiny networks because thousands of games can run at once on a GPU. I also tried PPO, the standard reinforcement learning method (section 8).

**Three simple players** set the scale on 6×6:

| | fill | wins | steps per food |
|---|---|---|---|
| Random moves | 9% | 0% | 41 |
| Greedy (go toward the food, avoid instant death) | 43% | 0% | 4.9 |
| Fixed loop through every cell (a Hamiltonian cycle) | 100% | 100% | 9.0 |

Greedy is fast but traps itself in 98% of its games. The loop never loses but ignores the food. A good learned player should survive like the loop and eat faster than it.

## 1. With all 55 inputs, even a linear model wins

I trained seven sizes, from a plain linear model (no hidden layer) up to 64 hidden neurons, three runs each, all with the full 55 inputs.

Size barely mattered. The linear model has 168 parameters (672 bytes) and filled 99.5% of the board, winning 98.1% of games. The biggest model, with 3,779 parameters, did no better (99.4% fill, 97.3% wins).

Some runs failed, but not because the model was small. One run each of the 2, 8 and 16 neuron models got stuck at about half the board, while other runs of the same size won. That is bad luck in training, not a lack of brain. From here on I report how many runs succeed, not just the best one.

## 2. Which inputs matter?

**Scramble test.** While a trained model plays, I shuffle one input between games, so it gets real looking values from the wrong game. The bigger the drop in score, the more the model relies on that input.

![Scramble test on 6×6](../figures/F6_importance_n6.svg)

*Score drop when one input (left) or a whole group (right) is scrambled. Decoys in orange.*

The decoys came last (49th, 51st and 54th of 55), so the test works. The top three: "can I reach my tail if I go ahead", "can I reach my tail if I go left" and "is the food straight ahead". The free space check, the other search input, barely mattered.

**Remove and retrain.** Scrambling shows what one trained model uses. To see what the game *needs*, I trained new models with each group removed.

![Remove and retrain](../figures/F6b_remove_retrain.svg)

*Each dot is one retrained model. The grey band is the range of models that had every input.*

Even removing the decoys, which carry nothing, gave one run 0.95 and the other 1.94 out of 2. So with two runs, small differences mean nothing. Only two groups are clearly needed. Without **food** inputs the snake survives but wanders and starves. Without the **tail** group it almost never wins. Removing the 5×5 view made models slightly *better*: fewer inputs, easier training.

I also tried letting training switch inputs off by itself, with a penalty for each input kept. Models kept only 17 or 18 inputs and still filled 94 to 96% of the board. But the switches did not reliably turn off the decoys, so I didn't trust this method much.

## 3. How few inputs are enough?

I ranked the inputs with the scramble test, kept the top few, retrained, and repeated with fewer each time.

| inputs kept | fill | wins | which ones |
|---|---|---|---|
| 55 | 98.8% | 92.7% | all |
| 10 | 99.7% | 98.5% | |
| **6** | **99.3%** | **93.5%** | danger on the right, food is ahead, hunger, tail reachable ahead / left / right |
| 3 | 87.3% | 52.7% | food is ahead, tail reachable ahead / right |
| 2 | 9.8% | 0% | food is ahead, tail reachable right |

**Six inputs are enough to win 93.5% of games.** Three of them ask the same question: "if I move this way, can I still reach my tail?". Following your tail is a known safe strategy, because the tail always moves out of the way. It also covers danger for free, since moving into a wall leaves the tail out of reach.

With only 3 yes/no inputs there are just 8 possible situations and 3 choices in each. So any network on those inputs is really one of 3⁸ = 6,561 possible players. That is few enough to test every single one on the GPU, in 13 seconds.

![Every possible player for tiny input sets](../figures/F7b_exhaustive_n6.svg)

*Blue: the best possible player for that input set. Orange ring: what step by step training found. Green diamond: the same inputs trained from scratch.*

The trained 3 input model turned out to be *exactly* the best possible player. At 2 inputs the step by step training got stuck (9.8% against a possible 34.8%), but training from scratch found the best answer. With so few yes/no inputs, small weight changes rarely change any decision, so training can get stuck on a flat spot. The information was there all along.

I then tested every pair and every set of three among nine yes/no inputs: 551,124 players in about ten minutes. The best set of three anywhere is the one the ranking picked. Without any tail check, the best three inputs reach only about 50% fill. One tail question raises that to 87%.

The best 3 input player, written out:

```text
if the food is ahead and going ahead keeps my tail reachable:    go straight
elif turning right keeps my tail reachable:                      turn right
elif going ahead keeps my tail reachable:                        go straight
else:                                                            turn left
```

Four lines and no neural network, and it wins more than half of all 6×6 games.

## 4. The map: inputs against model size

Next I trained every model size on several input sets, two runs each, 98 models in all. Two of the sets have no search inputs at all:

* **No flood fills (49 inputs):** everything except the free space and tail checks.
* **Classic (6 inputs):** danger and food direction, ahead, left and right. These are what most Snake AI tutorials use.

![The map on 6×6](../figures/F8_heatmap_n6.svg)

*Each cell shows fill and wins for the better of two runs, with the parameter count in the corner. A yellow box marks the smallest model in each row that wins at least 90%.*

**With the right 10 inputs, nearly every size wins.** Every model on the 10 inputs wins at least 98% with its better run. This includes a network with 2 hidden neurons and **31 parameters**, and a plain linear model with **33 parameters** that won 99.5%. The 10 inputs are: danger on the right, food ahead, the three tail checks, hunger, and four cells next to the head.

**Below 10 inputs, a hidden layer starts to help.** On the 6 inputs, the linear model fills 93% of the board but wins only about 60%. It almost never crashes. It starves, because it can circle safely but can't tell when to leave the loop for the food. Four hidden neurons (43 parameters) fix that and win 94%.

**Without flood fills, my first answer was wrong.** In the map, the no search models looked much worse: 50 to 94% fill and very few wins. But their training curves were still rising. So I trained them again with eight times the budget.

![Short and long training without flood fills](../figures/F8b_long_training_n6.svg)

*Hollow dots: short training. Filled dots: eight times longer. Blue: no flood fills. Orange: the classic 6 inputs.*

With longer training, **all 15 no search models filled at least 99% of the board and won 96 to 99.8% of games.** That includes a linear model with **150 parameters and no search of any kind**, winning 96 to 98%. They also eat about as fast as the fixed loop (8 to 9.5 steps per food, the loop needs 9.0).

So the search inputs are not where the intelligence must live. They make things cheaper: a network five times smaller (31 parameters against 150), and much easier training. If I had stopped at the short runs, I would have reported the opposite.

How do the no search models avoid traps? The scramble test shows they rely almost only on the cells right next to the head. I also measured how often the snake leaves each cell in the same direction, across 200 games. A fixed loop scores 1.0. Once the snake fills half the board, the 16 neuron model scores 0.998. **It taught itself a fixed loop through every cell**, without being told such a loop exists. The 150 parameter linear model stays flexible (0.67) and still wins.

**The classic inputs hit a wall.** Every classic model ends at 54 to 65% fill and never wins, from 21 parameters to 643. Eight times more training changed nothing. Seven of them end on the exact same numbers, because with six yes/no inputs there are only 64 situations, so very different networks end up as the same lookup table. These six inputs simply do not hold the information needed to avoid traps.

## 5. Inside the 31 parameter winner

![The 31 parameter network](../figures/F12a_weights_n6.svg)

That is the whole network. The thickest lines come from the three tail checks, the cell ahead, and hunger.

Can it be written as plain rules? I fitted a decision tree to the network's moves and then let the *tree* play. My first tree agreed with the network on 99.1% of moves but won only 49.6% of games, half as many. The 0.9% of moves it got wrong were exactly the moments that decide a game. So I grew the tree until it *played* as well, not just agreed.

![Agreement against playing strength](../figures/F12c_tree_curve_n6.svg)

*Grey: how often the tree copies the network. Blue: how often the tree wins on its own.*

With **20 rules** the tree wins 96.6% of games (the network wins 98.0%). Written in Python it is 59 lines ([results/e8_tree_n6.py](../results/e8_tree_n6.py)). Its first rule is the whole strategy in short:

```python
if not tail_reachable_ahead:
    return "right" if tail_reachable_right else "left"
```

The rest is about *when* to go for the food. It only knows "is the food ahead?", so when it gets hungry it keeps turning right until the food lines up, then goes straight for it.

Lesson: a copy that agrees 99% of the time can still play far worse. The rare moves are the ones that matter.

## 6. A bigger board: 8×8

On 8×8 a full game is about three times longer, so training is slower. With all 55 inputs the picture matched 6×6, only noisier. The linear model (168 parameters) again did well, winning 93.7% with its better run. Three of seven sizes had a run stuck at about 40% fill. The best 8×8 model overall was a 32 neuron model at 98.0% wins. The scramble test picked **the same top four inputs as on 6×6**, and removing groups gave the same story.

**Does the small board recipe carry over?** I took the exact 10 inputs picked on 6×6 and trained tiny models on 8×8 from scratch.

| model | parameters | fill (run 1 / run 2) | wins (run 1 / run 2) |
|---|---|---|---|
| 2 hidden neurons | 31 | 32% / 28% | 0% / 0% |
| **linear** | **33** | 33% / **99.5%** | 0% / **97.5%** |
| 4 hidden neurons | 59 | 93% / 99.1% | 66% / 92.3% |
| 8 hidden neurons | 115 | 94% / 99.0% | 74% / 88.3% |

**Yes. 33 parameters win 97.5% of 8×8 games**, better than the 168 parameter model with all 55 inputs. What doesn't carry over is reliability: 4 of 12 runs got stuck around 30%, so on bigger boards you want more runs.

![The 33 parameter model on 8×8](../figures/F2_gameplay_n8.gif)

*The 33 parameter model (left), greedy (middle) and the fixed loop (right) on the same 8×8 game.*

It plays it safe: 26.6 steps per food against 16.0 for the fixed loop. It wins by following its tail, not by racing. As rules, a 32 rule tree wins 95.0% (the network 97.5%), while a 6 rule tree that agrees on 99% of moves wins only 61%.

## 7. Is there a size where it "clicks"?

On the 6 inputs, I trained every size from 1 to 24 hidden neurons, three runs each.

![Model sizes on the 6 inputs](../figures/F10_jump_n6.svg)

*One dot per run. Grey: trapped itself early. Yellow: survives but rarely wins. Blue: wins at least 85%.*

There is no sharp point. One neuron never gets past 38% fill. From 4 neurons up, the best run reaches about 90% wins or more, and more neurons don't raise that. What more neurons buy is reliability: only at 24 neurons did all three runs win over 90%. Bigger networks were not more *capable* here, just easier to *train*.

## 8. Evolution strategies or PPO?

I gave both methods the same compute (2 GPU minutes per run) on two setups, two runs each.

| inputs and model | method | fill | wins |
|---|---|---|---|
| classic 6 inputs, 83 parameters | evolution strategies | 64% / 57% | 0% / 0% |
| | PPO | 52% / 50% | 0.6% / 0.2% |
| 6 picked inputs, 163 parameters | evolution strategies | **99.8% / 99.4%** | **97.8% / 94.9%** |
| | PPO | 92.5% / 92.1% | 37% / 33% |

Evolution strategies won clearly. PPO learned to survive but not to finish games. To be fair, I didn't tune PPO for this game. But tiny networks suit evolution strategies well, since testing hundreds of small changes at once is cheap.

## 9. How do people do?

I didn't run my own human study. A 2026 paper did one on this exact board size: 18 people played Snake on 6×6, five games each, in two modes ([O'Hagan, *Player Experience and the Mathematics of Snake*, IEEE GEM 2026](https://eprints.gla.ac.uk/395865/)). In one mode the snake moves by itself, like the old phone game. In the other it waits for each key press, which is the fair comparison, because my models never face a clock. The paper's score is the snake's length as a share of the board, the same as my fill.

| 6×6 | fill | wins |
|---|---|---|
| People, real time | 23.7% | 0% |
| Greedy | 43% | 0% |
| Classic 6 input network | 65% | 0% |
| People, no time pressure | 75.7% | 47.8% |
| **31 parameter network** | **99.7%** | **98.0%** |
| Fixed loop | 100% | 100% |

Under time pressure, people do worse than greedy. With all the time they want, they beat every classic input model but fall well short of the 31 parameter network. Treat this as context only: different game code, different games, and 90 games per mode against my 1,000. If you want to add yourself, the [play page](index.html) has a study mode with the same test games the models played.

## How it runs fast

Training means playing millions of games, so I built a Snake simulator that runs thousands of games at once as PyTorch tensors on the GPU.

![One step of the batched simulator](../figures/F1_arena.svg)

The key trick: instead of storing the snake as a list of cells, each game keeps a grid where every body cell holds *how many steps until it is free again*. The tail is 1, the head is the snake's length, empty cells are 0. Moving is "subtract 1 from every body cell and write the length at the new head". Eating is "skip the subtraction". No lists and no loops over games.

My first version ran at the same speed for 64 games or 16,384. The GPU was waiting on Python to send many tiny operations. Batching the inputs and using `torch.compile` cut one step from 11.7 ms to 1.1 ms. With all inputs it runs 2.6 million game steps per second on an RTX 2070, about 45 times the CPU. The flood fills are the slowest part by far: without them it runs 25 million steps per second.

The Python game, the GPU simulator and the website's JavaScript share one random number function, so a game seed gives the exact same game everywhere. Tests check that all three match step by step, input by input.

## What to keep in mind

* **Budgets, not limits.** Every model trained for a fixed budget. A "can't" in this post means "didn't, within the budget". This already fooled me once with the no search models.
* **Few runs.** Most setups had 2 or 3 runs, and two runs of the same setup can differ a lot. I only trust large differences, or ones another test confirms.
* **Hand made inputs.** The 55 inputs are my menu, and the flood fill inputs do some planning for the network. "How small" always depends on "which inputs".
* **Humans from another study.** The human numbers come from a published study with its own game code, so they show scale, not a matched test.
