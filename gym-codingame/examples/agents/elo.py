import math

class EloRating:
    def __init__(self, k_factor=32, initial_rating=1200):
        self.k_factor = k_factor
        self.initial_rating = initial_rating
        self.ratings = {}  # agent_id -> rating

    def get_rating(self, agent_id):
        return self.ratings.get(agent_id, self.initial_rating)

    def expected_score(self, rating_a, rating_b):
        return 1.0 / (1.0 + math.pow(10, (rating_b - rating_a) / 400.0))

    def update(self, agent_a, agent_b, score_a):
        """
        Update ratings based on match result.
        score_a: 1.0 for win, 0.5 for draw, 0.0 for loss
        """
        rating_a = self.get_rating(agent_a)
        rating_b = self.get_rating(agent_b)
        
        expected_a = self.expected_score(rating_a, rating_b)
        expected_b = self.expected_score(rating_b, rating_a)
        
        score_b = 1.0 - score_a
        
        new_rating_a = rating_a + self.k_factor * (score_a - expected_a)
        new_rating_b = rating_b + self.k_factor * (score_b - expected_b)
        
        self.ratings[agent_a] = new_rating_a
        self.ratings[agent_b] = new_rating_b
        
        return new_rating_a, new_rating_b

    def set_rating(self, agent_id, rating):
        self.ratings[agent_id] = rating
