# Fine-tuning for Ukrainian Grammatical Error Correction
_Prepared by: Taras Kopach_
## Task
This assignment focuses on grammatical error correction on ukrainian corpora by finetuning open weight LLMs (under 8B parameters). Model's corrections are evaluated by edit F1 score.
## EDA
Before any work could be done I had to run a data exploration flow on the train set. Pushing just from the data card the corpora were known. Train samples only contained a portion of UA-GEC, whereas the test set had some Omni-GEC samples.


![](assets/eda/length_distribution.png)
Length distribution said that most samples are around 700-800 words long. Longest sample contained 5924 tokens.

Below, an edit distance distribution is presented. It counts how many samples were edited by measure the amount edited tokens. Most edits are minor so that means this GEC corpus focused on grammatical case and small changes of words like "із, з" or punctuation.

![](assets/eda/edit_distance.png)

In more detail: the most common token substitutions are presented, from most frequent to least
![](assets/eda/token_substitutions.png)

Normalization also matters, there are different variants the same symbols, so this fact needs to be taken into consideration. 

![](assets/eda/symbol_variants.png)

Despite that, there are samples that had no edits at all, these cases were dropped later on.

## Baselines
Before any finetuning could be applied a baseline has to be measure. The methodology written out in the kaggle competition requested a model under 8B parameters, so I've decided to use Qwen and Mamay on 4 billion params.
For the code I used the base components from the starter notebook, removed the finetuning part, and worked with some validation split eval.

As a result, qwen gave a better score of 0.38, Mamay fumbled it and gave 0.18 on the public leaderboard.

#### Output normalization
Despite the baseline results I tried to normalize the submission post hoc, just by replacing the quircky non ascii symbols. I increased the public leaderboard submission for qwen by 0.01, which is neat.

## Fine-tuning Qwen3-4B
Since Qwen outperformed Mamay, I've proceeded to finetune it only due to limited time. Once again I used the starter notebook for fine-tuning. Although the model improved, I messed up the error examples export, and it threw an exception :(. Luckily, the submission file survived and submission gave an overall score of 0.52 on the public leaderboard.


## Further experiemnts 1:
For additional experiments I thought of using a different model, and surfing through some UNLP papers I have managed to find an OmniGEC-Minimal-8B which was finetuned on OmniGEC. I know, this is a textbook example of data leakage (or not?), since test set has omni-gec samples and this is probably something you want to iterate on your next assignment document but the zero-shot itself gave me 0.

Comparing with zero-shot qwen, it produced less false positive edits, which was one of the main gains for the score. After that I decided to fine-tune it with the same LoRA config as Qwen, for one epoch, this was beneficiary since it contained ua-gec. Public leaderboard score went to up 0.56, best submission so far.

## Further experiments 2:
As for reference I've decided to try the findings of Kateryna Karpo and Artem Chernodub ([How Far Can Prompting Go for Minimal-Edit Ukrainian Grammatical
Error Correction?](https://aclanthology.org/2026.unlp-1.13.pdf))
Where they tried different prompt strategies mostly on commercial models. I wrote a longer prompt with explicit rules on what not to change (style, quotes, dashes, word order) and fine-tuned again. This time the performance was worse, I did not get failure examples, but most likely prompts were too specific and made the model make false positive corrections. 

