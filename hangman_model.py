# hangman_model.py
from collections import Counter

class HangmanModel:
    def __init__(self, train_words):
        """
        Initializes the Hangman model with a list of training words.
        We compute word frequencies and keep track of unique words.
        """
        self.train_words = train_words
        self.word_counts = Counter(train_words)
        self.unique_words = list(self.word_counts.keys())
        
        # Precompute global character frequency of the training words
        all_chars = []
        for word in train_words:
            all_chars.extend(list(word))
        self.global_char_freq = Counter(all_chars)

    def predict(self, maskedWord, guesses):
        """
        Predicts the next character for the given maskedWord and guesses dictionary.
        Args:
            maskedWord (str): e.g. "a_p_e"
            guesses (dict): dict of guessed letters, e.g. {'a': True, 'p': True}
        Returns:
            str: a single lowercase character not in guesses
        """
        # Candidate letters are all lowercase English alphabets not in guesses
        alphabet = "abcdefghijklmnopqrstuvwxyz"
        candidates = [c for c in alphabet if c not in guesses]
        if not candidates:
            return "a"  # Fallback

        # Step 1: Full-word dictionary matching
        # Filter training words of the same length that match the pattern
        matched_words = []
        word_len = len(maskedWord)
        
        for word in self.unique_words:
            if len(word) != word_len:
                continue
            
            # Check if this word matches the maskedWord pattern
            match = True
            for char_w, char_m in zip(word, maskedWord):
                if char_m == '_':
                    # If it's an underscore, the word's character at this position
                    # must NOT be in guesses (since it would have been revealed otherwise)
                    if char_w in guesses:
                        match = False
                        break
                else:
                    # If it's a revealed letter, it must match exactly
                    if char_w != char_m:
                        match = False
                        break
            
            if match:
                matched_words.append(word)

        # If we found full-word matches in the dictionary, guess based on them
        if matched_words:
            letter_scores = Counter()
            for word in matched_words:
                weight = self.word_counts[word]
                # We count the unique letters in the word to find which letter is most likely to be in the word
                unique_letters = set(word)
                for char in unique_letters:
                    if char not in guesses:
                        letter_scores[char] += weight
            
            if letter_scores:
                return letter_scores.most_common(1)[0][0]

        # Step 2: Masked Substring (N-gram) matching fallback with boundary padding
        # Pad maskedWord and training words with '^' and '$' to represent word boundaries
        padded_masked = "^" + maskedWord + "$"
        padded_len = len(padded_masked)
        
        letter_scores = Counter()
        max_window_size = 5
        
        # We loop over all positions in the original maskedWord that are underscores.
        # In padded_masked, the index is shifted by +1.
        for orig_i in range(word_len):
            if maskedWord[orig_i] != '_':
                continue
            
            i = orig_i + 1  # Shifted index in padded_masked
            
            # For this underscore, look at windows of size 1 to max_window_size containing index i
            for w_size in range(1, max_window_size + 1):
                # Check different window offsets containing i
                for offset in range(w_size):
                    start = i - offset
                    end = start + w_size
                    
                    # Ensure window is within boundaries of the padded masked word
                    if start < 0 or end > padded_len:
                        continue
                    
                    pattern = padded_masked[start:end]
                    
                    # Optimization: If the window is of size >= 2 and contains only underscores
                    # (no revealed letters or boundary markers), skip it as it adds only noise.
                    if w_size >= 2 and pattern.count('_') == w_size:
                        continue
                        
                    # Weight increases exponentially with window size
                    weight = 10 ** (w_size - 1)
                    
                    # Index of the current underscore relative to the start of the window
                    rel_idx = i - start
                    
                    # Search for matches in training words (padded)
                    for word in self.unique_words:
                        word_weight = self.word_counts[word]
                        padded_word = "^" + word + "$"
                        
                        # Find all substrings of the same length
                        for s_idx in range(len(padded_word) - w_size + 1):
                            sub = padded_word[s_idx : s_idx + w_size]
                            
                            # Check if sub matches the pattern
                            match = True
                            for j, (char_s, char_p) in enumerate(zip(sub, pattern)):
                                if char_p == '_':
                                    if char_s in guesses:
                                        match = False
                                        break
                                else:
                                    if char_s != char_p:
                                        match = False
                                        break
                            
                            if match:
                                # The character at rel_idx is the candidate letter
                                cand_char = sub[rel_idx]
                                if cand_char not in guesses and cand_char not in ('^', '$'):
                                    # Score = window weight * word occurrence frequency
                                    letter_scores[cand_char] += weight * word_weight

        if letter_scores:
            return letter_scores.most_common(1)[0][0]

        # Step 3: Global frequency fallback
        global_scores = [(char, count) for char, count in self.global_char_freq.most_common() if char not in guesses]
        if global_scores:
            return global_scores[0][0]

        return candidates[0]
