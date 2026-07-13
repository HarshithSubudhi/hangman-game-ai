# hangman_game.py
# Implements the game logic as described in the gameplay requirements

def play_game(solution, model_fn):
    """
    Plays a single Hangman game for the given solution word using the provided model function.
    Returns:
        maskedWord (str): The final state of the word (e.g. 'a p p _ e' or '_____')
        guesses (dict): The dictionary of all guessed characters
    """
    # 1. Initialize variables
    solution_len = len(solution)
    maskedWord = ["_"] * solution_len
    guesses = {}
    wrongGuess = 0

    # 2. Main game loop
    while True:
        # Check termination conditions before making a guess
        if wrongGuess >= 8:
            return "".join(maskedWord), guesses
        if "_" not in maskedWord:
            return "".join(maskedWord), guesses

        # Call the model function with the latest maskedWord and guesses
        # We pass maskedWord as a string (e.g., "_____") and guesses as a dictionary
        current_masked_str = "".join(maskedWord)
        
        # Get prediction from model
        predicted_char = model_fn(current_masked_str, guesses)
        
        # Validation on prediction
        if not predicted_char or len(predicted_char) != 1 or not predicted_char.isalpha():
            # If the model returns something invalid, we treat it as an empty prediction or error,
            # but to prevent infinite loops, we can default to a dummy character.
            predicted_char = '?'
            
        predicted_char = predicted_char.lower()

        # If the character is already guessed, ask the model for another prediction (no penalty)
        if predicted_char in guesses:
            continue
        
        # Else, add the character to guesses
        guesses[predicted_char] = True

        # If the character is present in the solution
        if predicted_char in solution:
            # Replace the "_" in maskedWord with the predicted character in all corresponding positions
            for idx, char in enumerate(solution):
                if char == predicted_char:
                    maskedWord[idx] = predicted_char
        else:
            # Increment wrongGuess by 1
            wrongGuess += 1
