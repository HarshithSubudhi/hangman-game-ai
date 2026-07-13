# Hangman AI Solver

A Python implementation of a Hangman game and a probabilistic AI solver that guesses letters based on vocabulary analysis, character n-grams, and word boundaries.

## How the AI Model Works
The model uses a three-tier fallback strategy to predict the best letter to guess next:
1. **Dictionary Matching**: It filters the training vocabulary for words that match the target word's length and revealed letter pattern. It then guesses the most frequent remaining letter.
2. **Substring Matching (N-grams)**: If no exact word match exists (e.g., for unseen words), it looks at context windows around underscores of size 1 to 5. It uses boundary padding (`^` and `$`) to respect prefixes and suffixes. It then matches these patterns against substrings of the training vocabulary.
3. **Global Frequency Fallback**: If no specific patterns match, it guesses the globally most common letters in the training dataset (e.g., `e`, `a`, `t`...).

## Project Structure
* `main.py`: Interactive CLI to play manually, watch the AI solve, or run evaluations.
* `hangman_model.py`: The AI solver logic.
* `hangman_game.py`: The game simulation loop and rules.
* `eval_hangman.py`: Runs evaluations on train/test splits and 5-fold cross-validation.
* `words.txt`: The word corpus used to train the model.

## Getting Started
Run the interactive console:
```bash
python main.py
```

## Performance
The solver was evaluated using a reproducible seed (`42`) on the `words.txt` dataset:

* **Scenario A (Seen Words in Test)**: 
  * **Mean Levenshtein Distance**: `0.0050`
  * **Win Rate**: `99.50%`
* **Scenario B (Unseen Words in Test)**:
  * **Mean Levenshtein Distance**: `1.2727`
  * **Win Rate**: `40.91%`
* **5-Fold Cross-Validation on Unseen Words**:
  * **Mean Levenshtein Distance**: `1.1262`
  * **Win Rate**: `31.43%`
