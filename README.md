# Swarm cascade simulator

One agent produces a wrong output. The next agent accepts it as valid and passes it on. This repo simulates how far that error travels through a population of interacting agents, and tests which oversight design still works when the population grows from ten agents to a thousand.

## Connection to the research

This is the applied side of "Governing the Swarm: Races, Agents and the Architecture of AI Oversight" (Rehman, 2026). The paper argues that agents which are individually safe can compose a system that is collectively unsafe, and points to two hazards named in the 2026 Australian government study on multi agent systems: cascading failure and monoculture. The simulator puts numbers on both and adds a third from the same report, oversight saturation, where agents produce work faster than people can review it.

## What it finds

With the default settings, the mean share of agents left holding the error is:

| Design | 10 agents | 100 agents | 1000 agents |
|---|---|---|---|
| No oversight | 0.56 | 0.55 | 0.58 |
| Human checkpoints | 0.24 | 0.44 | 0.60 |
| Circuit breaker | 0.53 | 0.12 | 0.01 |
| Model diversity | 0.28 | 0.07 | 0.02 |
| All three | 0.16 | 0.04 | 0.01 |

Human review cuts the cascade by more than half in a small swarm and does nothing in a large one. The review team reads a fixed number of handoffs per step, so the share it covers falls toward zero as the swarm grows. The two structural controls go the other way. A circuit breaker that halts the swarm after three flagged errors caps the damage at a fixed number of agents, which is a shrinking share of a growing population. Spreading agents across four base models instead of one pushes the error below the point where it sustains itself. Human oversight is a control for small systems. At scale the controls have to be built into the system.

## How to run

```
pip install -r requirements.txt
python swarm.py
pytest
```

## Outputs

`outputs/cascade_results.csv` has the mean and 95th percentile share of agents holding the error, the chance that most of the swarm is wrong, and the human review rate, for each design and size. `outputs/cascade_by_design.png` plots cascade size against swarm size and shows the review rate collapsing.

## How the model works

Each agent hands work to up to three others chosen at random and runs on one base model. A run starts with one wrong agent. A receiving agent accepts a wrong input with probability 0.55 if it shares a base model with the sender and 0.25 if it does not. Half of handoffs are sent for human review, the team can read 30 per step, and a reviewer catches a wrong handoff 90 percent of the time. The automated detector flags a wrong handoff 30 percent of the time and the breaker trips at three flags. Every setting is in `params.json`.

## Limitations

The acceptance probabilities are assumptions, not measurements, and the results are sensitive to them: the model has a tipping point where each wrong agent infects more than one other. Real agent systems have structure (pipelines, hierarchies, hubs) that a random graph ignores. Errors here are permanent and agents never correct each other, which overstates spread. A breaker that halts a whole swarm has a cost that the model does not count. The findings are about direction and scaling, not about the specific numbers.

Saif Rehman, MMAI, Smith School of Business, Queen's University
