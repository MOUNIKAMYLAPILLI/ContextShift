from collections import defaultdict, Counter

CORPUS = [
    "I applied for the software internship last week. Yesterday the HR team sent an email asking for my availability. I am really looking forward to the interview.",
    "Machine learning models require clean data for accurate predictions. When missing values are handled properly, the overall performance improves significantly.",
    "Hey there, I just finished my college project and it works great. Let us meet tomorrow to test the final demo together.",
    "The system architecture uses a transformer model to understand context across multiple sentences. This makes the output much more coherent.",
    "Thank you for your quick response. Please let me know if you need any additional documents from my side. Best regards.",
]

class TrigramBaseline:
    def __init__(self):
        self.trigrams = defaultdict(Counter)
        self._train()

    def _train(self):
        for sentence in CORPUS:
            words = sentence.lower().replace(".", "").replace(",", "").split()
            for i in range(len(words) - 2):
                key = (words[i], words[i + 1])
                self.trigrams[key][words[i + 2]] += 1

    def predict(self, text: str, top_k: int = 5):
        words = text.lower().replace(".", "").replace(",", "").split()
        if len(words) < 2:
            return []
        key = (words[-2], words[-1])
        counts = self.trigrams.get(key, {})
        total = sum(counts.values())
        if total == 0:
            return []
        return [(w, round((c / total) * 100, 2)) for w, c in counts.most_common(top_k)]