# main.py
import random
from hangman_game import play_game
from hangman_model import HangmanModel
from eval_hangman import run_evaluation, levenshtein_distance

# Visual stages for Hangman (up to 8 wrong guesses)
stages = [
    r'''
  +---+
  |   |
  O   |
 /|\  |
 / \  |
      |
=========
''', r'''
  +---+
  |   |
  O   |
 /|\  |
 /    |
      |
=========
''', r'''
  +---+
  |   |
  O   |
 /|\  |
      |
      |
=========
''', r'''
  +---+
  |   |
  O   |
 /|   |
      |
      |
=========
''', r'''
  +---+
  |   |
  O   |
  |   |
      |
      |
=========
''', r'''
  +---+
  |   |
  O   |
      |
      |
      |
=========
''', r'''
  +---+
  |   |
  |   |
      |
      |
      |
=========
''', r'''
  +---+
  |   |
      |
      |
      |
      |
=========
''', r'''
  +---+
      |
      |
      |
      |
      |
=========
'''
]

def get_all_words():
    try:
        with open('words.txt', 'r') as f:
            words_list = [w.strip().lower() for w in f.read().splitlines() if w.strip()]
        return words_list
    except FileNotFoundError:
        print("words.txt not found. Please add a word list file in the same folder.")
        exit()

def manual_hangman():
    words_list = get_all_words()
    chosen_word = random.choice(words_list)
    display = ["_"] * len(chosen_word)
    guessed_letters = set()
    lives = 8  # Increased to 8 as per new requirements

    print("\n-------------Welcome to Hangman-------------\n")
    print("Guess the word:- ", ' '.join(display))
    print(f"Lives: {lives}")
    print(stages[lives])

    while True:
        guess = input("Guess a Letter: ").lower()

        if len(guess) != 1 or not guess.isalpha():
            print("Please enter a single alphabetical letter.")
            continue

        # Check if letter was already guessed
        if guess in guessed_letters:
            print(f"You already guessed '{guess}'. Try a different letter.")
            continue
        else:
            guessed_letters.add(guess)

        if guess not in chosen_word:
            lives -= 1
            print(f"Wrong guess! '{guess}' is not in the word.")
        else:
            print(f"Good guess! '{guess}' is in the word.")

        for index, char in enumerate(chosen_word):
            if char == guess:
                display[index] = guess

        print("\nWord progress: ", ' '.join(display))
        print(f"Lives: {lives}")
        print(stages[lives])

        if "_" not in display:
            print("Congratulations! You Win!")
            break

        if lives == 0:
            print("Game Over. You Lose!")
            print(f"The word was: {chosen_word}")
            break

def ai_play_hangman_demo():
    """
    Simulates a Hangman game played by the AI, showing step-by-step progress.
    """
    words_list = get_all_words()
    solution = random.choice(words_list)
    
    # Train the model on the full list of words for the demo
    model = HangmanModel(words_list)
    
    print("\n------------- AI Play Demo -------------")
    print(f"Target word selected: {solution} (length: {len(solution)})")
    print(f"Initializing AI Model trained on {len(words_list)} words...")
    
    maskedWord = ["_"] * len(solution)
    guesses = {}
    wrongGuess = 0
    lives = 8

    print("\nInitial Word State: ", " ".join(maskedWord))
    print(stages[lives - wrongGuess])

    while True:
        if wrongGuess >= 8:
            print("\nAI ran out of lives! Game Over.")
            print(f"Final Masked Word: {''.join(maskedWord)}")
            print(f"Levenshtein Distance: {levenshtein_distance(solution, ''.join(maskedWord))}")
            break
        if "_" not in maskedWord:
            print("\nAI solved the word successfully! Win!")
            print(f"Final Word: {''.join(maskedWord)}")
            print(f"Levenshtein Distance: 0")
            break

        current_masked_str = "".join(maskedWord)
        predicted_char = model.predict(current_masked_str, guesses)
        
        # Format the guess
        predicted_char = predicted_char.lower()
        print(f"\nAI guesses: '{predicted_char}'")

        if predicted_char in guesses:
            print("(AI guessed a duplicate character. Retrying...)")
            continue
            
        guesses[predicted_char] = True

        if predicted_char in solution:
            print(f"-> Correct guess! '{predicted_char}' revealed.")
            for idx, char in enumerate(solution):
                if char == predicted_char:
                    maskedWord[idx] = predicted_char
        else:
            wrongGuess += 1
            print(f"-> Wrong guess! '{predicted_char}' not in word. (Remaining Lives: {lives - wrongGuess})")

        print("Word progress: ", " ".join(maskedWord))
        print(stages[lives - wrongGuess])

def main():
    while True:
        print("\n==========================================")
        print("     HANGMAN GAME & AI SOLVER PLATFORM    ")
        print("==========================================")
        print("1. Play Hangman manually")
        print("2. Watch the AI model play a game")
        print("3. Run AI Model Evaluation report")
        print("4. Exit")
        print("==========================================")
        
        choice = input("Enter choice (1-4): ").strip()
        if choice == '1':
            manual_hangman()
        elif choice == '2':
            ai_play_hangman_demo()
        elif choice == '3':
            run_evaluation()
        elif choice == '4':
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter a number from 1 to 4.")

if __name__ == "__main__":
    main()