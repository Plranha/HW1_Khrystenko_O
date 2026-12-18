from datetime import date as calendar_date

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, ConfigDict


class WeatherInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)

    city: str = Field(description='Назва міста (наприклад, "Kyiv", "Lviv")')
    days: int = Field(default=1, description='Кількість днів прогнозу (1-7)')

    @field_validator('city')
    @classmethod
    def city_not_empty(cls, v: str) -> str:
        if not v or len(v) < 2:
            raise ValueError('Назва міста повинна містити мінімум 2 символи')
        return v

    @field_validator('days')
    @classmethod
    def days_in_range(cls, v: int) -> int:
        if not 1 <= v <= 7:
            raise ValueError('Кількість днів має бути від 1 до 7')
        return v


class FlightInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)

    origin: str = Field(description='Місто вильоту (наприклад, "Kyiv")')
    destination: str = Field(description='Місто прибуття (наприклад, "Rome")')
    date: str = Field(description='Дата вильоту у форматі YYYY-MM-DD')

    @field_validator('origin', 'destination')
    @classmethod
    def city_valid(cls, v: str) -> str:
        if len(v) < 2:
            raise ValueError('Назва міста занадто коротка')
        return v

    @field_validator('date')
    @classmethod
    def date_format(cls, v: str) -> str:
        try:
            parsed = calendar_date.fromisoformat(v)
        except ValueError:
            raise ValueError('Введіть коректну дату у форматі YYYY-MM-DD')
        if parsed.isoformat() != v:
            raise ValueError('Дата повинна бути у форматі YYYY-MM-DD')
        if parsed < calendar_date.today():
            raise ValueError('Дата вильоту не може бути в минулому')
        return v


class HotelInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)

    city: str = Field(description='Місто для пошуку готелів')
    max_price: float = Field(description='Максимальна ціна за ніч у доларах')
    nights: int = Field(default=1, description='Кількість ночей (1-14)')

    @field_validator('city')
    @classmethod
    def city_valid(cls, v: str) -> str:
        if len(v) < 2:
            raise ValueError('Назва міста повинна містити мінімум 2 символи')
        return v

    @field_validator('max_price')
    @classmethod
    def price_positive(cls, v: float) -> float:
        if v <= 0:
            raise ValueError('Ціна повинна бути додатньою')
        return v

    @field_validator('nights')
    @classmethod
    def nights_range(cls, v: int) -> int:
        if not 1 <= v <= 14:
            raise ValueError('Кількість ночей має бути від 1 до 14')
        return v


class BudgetInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid", allow_inf_nan=False)

    flight_cost: float = Field(description='Вартість авіаквитка у доларах')
    hotel_cost_per_night: float = Field(description='Вартість готелю за ніч')
    nights: int = Field(description='Кількість ночей (1-14)')
    daily_food: float = Field(default=50.0, description='Щоденні витрати на їжу')

    @field_validator('nights')
    @classmethod
    def nights_range(cls, v: int) -> int:
        if not 1 <= v <= 14:
            raise ValueError('Кількість ночей має бути від 1 до 14')
        return v

    @field_validator('flight_cost', 'hotel_cost_per_night', 'daily_food')
    @classmethod
    def costs_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError('Витрати не можуть бути від\'ємними')
        return v


# Демонстраційні дані для перевірки роботи агента.
@tool(args_schema=WeatherInput)
def get_weather(city: str, days: int = 1) -> str:
    """Отримати умовний прогноз погоди для конкретного міста на 1–7 днів.
    Використовувати для запитів про погоду або рекомендацій щодо одягу.
    Дані симульовані, не є реальним прогнозом.
    """
    data = {
        'Kyiv': (15, 'Хмарно'),
        'Lviv': (12, 'Дощ'),
        'Odesa': (18, 'Сонячно'),
        'Rome': (22, 'Ясно'),
        'Paris': (16, 'Хмарно'),
    }
    aliases = {'київ': 'Kyiv', 'львів': 'Lviv', 'одеса': 'Odesa',
               'рим': 'Rome', 'париж': 'Paris'}
    city = aliases.get(city.casefold(), city.title())
    if city not in data:
        return f"Демонстраційні дані для {city} відсутні."
    temp, condition = data[city]
    return f"Mock: {city}: {temp}°C, {condition} (прогноз на {days} дн.)"


@tool(args_schema=FlightInput)
def search_flights(origin: str, destination: str, date: str) -> str:
    """Отримати умовну оцінку вартості перельоту в один бік у USD.
    Використовувати для запитів про авіаквитки або бюджет подорожі.
    Потрібні міста та дата. Дані не є реальними пропозиціями рейсів.
    """
    aliases = {'київ': 'Kyiv', 'львів': 'Lviv', 'одеса': 'Odesa',
               'рим': 'Rome', 'париж': 'Paris'}
    origin = aliases.get(origin.casefold(), origin.title())
    destination = aliases.get(destination.casefold(), destination.title())
    if origin.casefold() == destination.casefold():
        return "Помилка: міста вильоту та прибуття мають бути різними."
    price = 200 + len(origin) * 10 + len(destination) * 5
    return f"Mock: рейс {origin} → {destination} на {date}: від ${price}, умовна тривалість 2–3 год."


@tool(args_schema=HotelInput)
def find_hotels(city: str, max_price: float, nights: int = 1) -> str:
    """Отримати умовну оцінку проживання в межах бюджету у USD.
    Використовувати для пошуку житла або оцінки вартості готелю.
    Повертає демонстраційний тариф за ніч та загальну вартість, не бронювання.
    """
    price = min(max_price, 150)
    total = price * nights
    return f"Mock: {city}, готель від ${price:.2f}/ніч. За {nights} ноч. разом: ${total:.2f}."


@tool(args_schema=BudgetInput)
def calculate_budget(flight_cost: float, hotel_cost_per_night: float,
                     nights: int, daily_food: float = 50.0) -> str:
    """Розрахувати бюджет у USD за вартістю перельоту, готелю та харчування.
    Харчування розраховується на кількість днів, рівну кількості ночей.
    Використовувати після отримання всіх потрібних цін.
    """
    total = flight_cost + hotel_cost_per_night * nights + daily_food * nights
    return (f"Загальний бюджет: ${total:.2f} (переліт ${flight_cost:.2f}, "
            f"готель ${hotel_cost_per_night:.2f}×{nights}, їжа ${daily_food:.2f}×{nights})")


TOOLS = [get_weather, search_flights, find_hotels, calculate_budget]
