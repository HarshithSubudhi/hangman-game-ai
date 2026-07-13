# eval_hangman.py
import random
from collections import Counter
from hangman_game import play_game
from hangman_model import HangmanModel

def levenshtein_distance(s1, s2):
    """
    Computes the standard Levenshtein distance between s1 and s2.
    """
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
        
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = min(
                    dp[i-1][j] + 1,    # deletion
                    dp[i][j-1] + 1,    # insertion
                    dp[i-1][j-1] + 1   # substitution
                )
    return dp[m][n]

def evaluate(train_words, test_words, model_class=HangmanModel, **model_kwargs):
    """
    Trains a model on train_words and evaluates it on test_words.
    Returns:
        mean_lev_dist (float)
        win_rate (float)
    """
    model = model_class(train_words, **model_kwargs)
    total_lev_dist = 0
    wins = 0
    total_games = len(test_words)

    for word in test_words:
        # Define the prediction function using our trained model
        def model_fn(maskedWord, guesses):
            return model.predict(maskedWord, guesses)
            
        final_masked_word, guesses = play_game(word, model_fn)
        
        # Calculate Levenshtein distance between target word and final prediction
        dist = levenshtein_distance(word, final_masked_word)
        total_lev_dist += dist
        
        if "_" not in final_masked_word:
            wins += 1

    mean_lev_dist = total_lev_dist / total_games
    win_rate = wins / total_games
    return mean_lev_dist, win_rate

def run_kfold_cv(all_words, num_folds=5, **model_kwargs):
    """
    Runs K-fold cross-validation on unique words.
    """
    unique_words = sorted(list(set(all_words)))
    random.seed(42)
    random.shuffle(unique_words)
    
    fold_size = len(unique_words) // num_folds
    lev_distances = []
    win_rates = []
    
    for i in range(num_folds):
        start = i * fold_size
        end = (i + 1) * fold_size if i < num_folds - 1 else len(unique_words)
        
        test_unique = unique_words[start:end]
        train_unique = [w for w in unique_words if w not in test_unique]
        
        # Map back to full counts for training set to retain frequencies
        train_full = [w for w in all_words if w in train_unique]
        test_full = test_unique
        
        mean_lev, win_rate = evaluate(train_full, test_full, HangmanModel, **model_kwargs)
        lev_distances.append(mean_lev)
        win_rates.append(win_rate)
        
    return sum(lev_distances) / len(lev_distances), sum(win_rates) / len(win_rates)

def run_evaluation():
    # Load words
    try:
        with open('words.txt', 'r') as f:
            all_words = f.read().splitlines()
    except FileNotFoundError:
        print("Error: words.txt not found.")
        return

    # Filter out empty lines or invalid words just in case
    all_words = [w.strip().lower() for w in all_words if w.strip()]
    if not all_words:
        print("Error: words.txt is empty.")
        return

    print("==========================================")
    print("        HANGMAN EVALUATION REPORT         ")
    print("==========================================")
    print(f"Total words in corpus: {len(all_words)}")
    print(f"Unique words in corpus: {len(set(all_words))}")
    print()

    # Set seed for reproducibility
    random.seed(42)

    # Evaluate default model parameters
    print("Evaluating Default Model (w_size 1-5, exponential weight)...")
    
    # 1. Seen Words evaluation
    shuffled_words = list(all_words)
    random.shuffle(shuffled_words)
    split_idx_a = int(len(shuffled_words) * 0.8)
    train_a = shuffled_words[:split_idx_a]
    test_a = shuffled_words[split_idx_a:]
    mean_lev_a, win_rate_a = evaluate(train_a, test_a)
    print(f"Scenario A (Random Split of All Lines - Seen Words in Test):")
    print(f"  Mean Levenshtein: {mean_lev_a:.4f} | Win Rate: {win_rate_a * 100:.2f}%")

    # 2. Unseen Words evaluation
    unique_words = sorted(list(set(all_words)))
    random.shuffle(unique_words)
    split_idx_b = int(len(unique_words) * 0.8)
    train_unique = unique_words[:split_idx_b]
    test_unique = unique_words[split_idx_b:]
    train_b = [w for w in all_words if w in train_unique]
    test_b = test_unique
    mean_lev_b, win_rate_b = evaluate(train_b, test_b)
    print(f"Scenario B (Random Split of Unique Words - Unseen Words in Test):")
    print(f"  Mean Levenshtein: {mean_lev_b:.4f} | Win Rate: {win_rate_b * 100:.2f}%")
    print()

    # 3. K-Fold Cross Validation on Unseen Words
    print("Running 5-Fold Cross Validation on Unseen Words...")
    cv_lev, cv_win = run_kfold_cv(all_words, num_folds=5)
    print(f"  CV Mean Levenshtein: {cv_lev:.4f} | CV Win Rate: {cv_win * 100:.2f}%")
    print("==========================================")

if __name__ == "__main__":
    run_evaluation()
