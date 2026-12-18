import unittest
from datetime import date, timedelta

from pydantic import ValidationError
from tools import get_weather, search_flights, find_hotels, calculate_budget


class ToolTests(unittest.TestCase):
    def test_weather(self):
        self.assertIn("15°C", get_weather.invoke({"city": "Kyiv", "days": 3}))

    def test_weather_invalid(self):
        for args in [{"city": " ", "days": 1}, {"city": "Kyiv", "days": 8}]:
            with self.subTest(args=args), self.assertRaises(ValidationError):
                get_weather.invoke(args)

    def test_flight(self):
        self.assertIn("$260", search_flights.invoke({
            "origin": "Kyiv", "destination": "Rome",
            "date": (date.today() + timedelta(days=30)).isoformat(),
        }))

    def test_flight_invalid(self):
        for value in ["2027-02-30", "2027-99-99", "2000-01-01"]:
            with self.subTest(value=value), self.assertRaises(ValidationError):
                search_flights.invoke({"origin": "Kyiv", "destination": "Rome", "date": value})

    def test_hotels(self):
        self.assertIn("$240.00", find_hotels.invoke({
            "city": "Lviv", "max_price": 80, "nights": 3,
        }))

    def test_hotels_invalid(self):
        for city, price, nights in [(" ", 80, 3), ("Lviv", -1, 3), ("Lviv", 80, 0)]:
            with self.subTest(city=city, price=price, nights=nights), self.assertRaises(ValidationError):
                find_hotels.invoke({"city": city, "max_price": price, "nights": nights})

    def test_budget(self):
        self.assertIn("$740.00", calculate_budget.invoke({
            "flight_cost": 260, "hotel_cost_per_night": 100, "nights": 3, "daily_food": 60,
        }))

    def test_budget_invalid(self):
        valid = {"flight_cost": 260, "hotel_cost_per_night": 100, "nights": 3, "daily_food": 60}
        for key, value in [("flight_cost", -1), ("nights", -3), ("daily_food", float("nan"))]:
            with self.subTest(key=key), self.assertRaises(ValidationError):
                calculate_budget.invoke(dict(valid, **{key: value}))


if __name__ == "__main__":
    unittest.main()
