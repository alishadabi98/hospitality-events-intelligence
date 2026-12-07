"""Synthetic (simulated) data for the Events/MICE and E-learning business lines.

IMPORTANT: Everything produced here is SIMULATED. No real company records are used.
The generators encode realistic, documented assumptions (Yerevan seasonality,
Armenian public holidays, the COVID-19 shock in 2020-21, post-2022 growth in
international visitors) so that the analytics and ML workflows can be demonstrated
end-to-end. Every assumption is a named parameter below so it can be reviewed
and replaced with real figures later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hei.config import SEED, SYNTHETIC

# ----------------------------------------------------------------------------- #
# Shared assumptions
# ----------------------------------------------------------------------------- #
# Relative event demand by month in Yerevan (spring & autumn peaks, quiet Jan / Aug)
MONTH_SEASONALITY = {1: .35, 2: .6, 3: .9, 4: 1.2, 5: 1.45, 6: 1.3, 7: .9,
                     8: .55, 9: 1.4, 10: 1.45, 11: 1.1, 12: .75}
# Armenian public holidays / no-event days (month, day)
ARMENIAN_HOLIDAYS = {(1, d) for d in range(1, 8)} | {(1, 28), (3, 8), (4, 24), (5, 1),
                     (5, 9), (5, 28), (7, 5), (9, 21), (12, 31)}
# Multiplicative demand shock by year (COVID-19 in 2020-21, recovery and growth after)
YEAR_FACTOR = {2019: 0.85, 2020: 0.30, 2021: 0.55, 2022: 1.00, 2023: 1.20, 2024: 1.32, 2025: 1.40}


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ----------------------------------------------------------------------------- #
# Events / exhibitions / trade fairs
# ----------------------------------------------------------------------------- #
EVENT_TYPES = {
    #                     share, attendees(mu,sigma lognormal), days, ticket USD, int'l share
    "Conference":          (0.26, (np.log(220), 0.55), (1, 3), 60, 0.35),
    "Exhibition":          (0.16, (np.log(1200), 0.60), (2, 4), 12, 0.25),
    "Trade Fair":          (0.12, (np.log(2500), 0.55), (3, 4), 15, 0.40),
    "Corporate Event":     (0.22, (np.log(120), 0.50), (1, 2), 0, 0.15),
    "Gala & Banquet":      (0.10, (np.log(250), 0.40), (1, 1), 90, 0.10),
    "Training Workshop":   (0.14, (np.log(45), 0.45), (1, 3), 120, 0.20),
}
INDUSTRIES = ["Tourism & Hospitality", "IT & Technology", "Food & Beverage", "Wine & Brandy",
              "Healthcare", "Education", "Construction & Real Estate", "Finance & Banking"]
INDUSTRY_P = [0.22, 0.20, 0.12, 0.08, 0.10, 0.10, 0.09, 0.09]
CLIENT_TYPES = ["Corporate", "Association", "Government / NGO", "International Organizer"]
CLIENT_P = [0.45, 0.20, 0.15, 0.20]
# share of sold value spent on production (AV, decor, logistics, subcontractors)
PRODUCTION_COST_SHARE = {"Conference": (0.45, 0.60), "Exhibition": (0.22, 0.38), "Trade Fair": (0.18, 0.32),
                         "Corporate Event": (0.05, 0.20), "Gala & Banquet": (0.55, 0.70),
                         "Training Workshop": (0.40, 0.55)}
VENUES = ["Hotel Ballroom", "Expo Center", "Conference Hall", "Outdoor / Garden", "Partner Venue"]


def generate_events(start="2019-04-01", end="2025-12-31", base_per_year=110, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    days = days[[(d.month, d.day) not in ARMENIAN_HOLIDAYS for d in days]]
    w = np.array([MONTH_SEASONALITY[d.month] * YEAR_FACTOR[d.year]
                  * (0.55 if d.dayofweek == 6 else 1.0) for d in days])
    expected_total = base_per_year * len(days) / 365 * w.mean()
    n = rng.poisson(expected_total)
    dates = pd.DatetimeIndex(rng.choice(days, size=n, p=w / w.sum())).sort_values()

    types = list(EVENT_TYPES)
    etype = rng.choice(types, size=n, p=[EVENT_TYPES[t][0] for t in types])
    rows = []
    for i, (d, t) in enumerate(zip(dates, etype)):
        _, (mu, sg), (dmin, dmax), price, intl = EVENT_TYPES[t]
        covid = (pd.Timestamp("2020-03-15") <= d <= pd.Timestamp("2021-06-30"))
        fmt = rng.choice(["In-person", "Hybrid", "Online"], p=[0.25, 0.35, 0.40] if covid
                         else ([0.80, 0.15, 0.05] if d.year >= 2022 else [0.90, 0.08, 0.02]))
        industry = rng.choice(INDUSTRIES, p=INDUSTRY_P)
        client = rng.choice(CLIENT_TYPES, p=CLIENT_P)
        duration = int(rng.integers(dmin, dmax + 1))
        registered = int(np.exp(rng.normal(mu, sg)) * (1.15 if client == "International Organizer" else 1)
                         * (0.6 if fmt == "Online" else 1))
        registered = max(registered, 10)
        lead = int(np.clip(rng.gamma(3, 25 if t in ("Trade Fair", "Exhibition") else 12), 7, 365))
        marketing = float(np.round(registered * rng.uniform(1.5, 4.0) * (1.3 if t in ("Exhibition", "Trade Fair") else 1), 0))
        # show-up rate rises with marketing intensity, in-person events and longer lead time
        show_logit = 1.3 + 0.15 * np.log1p(marketing / registered) + 0.002 * lead - 0.4 * (fmt == "Online")
        show_rate = float(np.clip(_sigmoid(show_logit + rng.normal(0, 0.35)), 0.35, 0.98))
        attended = int(round(registered * show_rate))
        ticket = 0 if price == 0 else float(np.round(price * rng.uniform(0.7, 1.4) * (0.5 if fmt == "Online" else 1), 0))
        n_sponsors = int(rng.poisson(1.5 if t in ("Corporate Event", "Training Workshop") else 5))
        sponsorship = float(np.round(n_sponsors * rng.lognormal(np.log(1500), 0.6), 0))
        client_fee = float(np.round((registered ** 0.8) * rng.uniform(35, 70) * duration
                                    * (0.55 if fmt == "Online" else 1), 0))
        # exhibitions & trade fairs earn mostly from exhibitor booths
        n_exhibitors = int(registered / rng.uniform(18, 30)) if t in ("Exhibition", "Trade Fair") else 0
        booth_revenue = float(np.round(n_exhibitors * rng.uniform(700, 1600) * (0.3 if fmt == "Online" else 1), 0))
        intl_share = float(np.clip(rng.normal(intl + (0.1 if d.year >= 2022 else 0)
                                              + (0.15 if client == "International Organizer" else 0), 0.08), 0, 0.9))
        room_nights = 0 if fmt == "Online" else int(attended * intl_share * max(duration, 1) * rng.uniform(0.6, 1.0))
        revenue = client_fee + ticket * attended + sponsorship + booth_revenue
        venue_cost = (0 if fmt == "Online" else attended ** 0.85 * rng.uniform(8, 15) * duration)
        catering = (0 if fmt == "Online" else attended * duration * rng.uniform(9, 22))
        staff = duration * rng.uniform(400, 900) * (1 + registered / 800)
        # AV, decor, logistics, subcontractors and commissions scale with what is sold
        production = (client_fee + booth_revenue + ticket * attended) * rng.uniform(*PRODUCTION_COST_SHARE[t])
        cost = venue_cost + catering + staff + marketing + production
        sat = float(np.clip(rng.normal(4.1 + 0.3 * (show_rate - 0.75) - 0.2 * (fmt == "Online")
                                       + 0.1 * (t == "Gala & Banquet"), 0.35), 1, 5))
        rows.append(dict(
            event_id=f"EV{i + 1:05d}", event_date=d.date(), year=d.year, month=d.month,
            event_type=t, format=fmt, industry=industry, client_type=client,
            venue=rng.choice(VENUES) if fmt != "Online" else "Virtual",
            duration_days=duration, booking_lead_days=lead, registered_attendees=registered,
            actual_attendees=attended, show_up_rate=round(show_rate, 3), ticket_price_usd=ticket,
            n_exhibitors=n_exhibitors, booth_revenue_usd=booth_revenue,
            n_sponsors=n_sponsors, sponsorship_usd=sponsorship, marketing_spend_usd=marketing,
            international_share=round(intl_share, 3), hotel_room_nights_generated=room_nights,
            revenue_usd=round(revenue, 0), cost_usd=round(cost, 0),
            profit_usd=round(revenue - cost, 0), satisfaction_score=round(sat, 2),
        ))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- #
# E-learning platform for hospitality & event personnel
# ----------------------------------------------------------------------------- #
COURSES = [
    # id, title, category, level, modules, hours, price
    ("C01", "Front Office Excellence", "Front Office", "Beginner", 8, 10, 79),
    ("C02", "Revenue Management Fundamentals", "Revenue & Sales", "Intermediate", 10, 16, 149),
    ("C03", "Housekeeping Standards & Quality", "Housekeeping", "Beginner", 6, 7, 59),
    ("C04", "Food & Beverage Service Mastery", "F&B", "Beginner", 9, 12, 89),
    ("C05", "Event Planning & Project Management", "Events & MICE", "Intermediate", 12, 20, 169),
    ("C06", "Exhibition & Trade Fair Operations", "Events & MICE", "Advanced", 10, 18, 189),
    ("C07", "Guest Experience & Complaint Handling", "Customer Service", "Beginner", 6, 6, 49),
    ("C08", "Hospitality Digital Marketing", "Revenue & Sales", "Intermediate", 9, 14, 129),
    ("C09", "Health, Safety & Food Hygiene", "Compliance", "Beginner", 5, 5, 39),
    ("C10", "Leadership for Hotel Supervisors", "Leadership", "Advanced", 11, 22, 199),
    ("C11", "Data-Driven Hotel Management", "Revenue & Sales", "Advanced", 12, 24, 219),
    ("C12", "Business English for Hospitality", "Languages", "Intermediate", 14, 28, 99),
]
ROLES = ["Front Desk Agent", "Housekeeping Staff", "F&B Server", "Chef / Kitchen Staff",
         "Event Coordinator", "Sales & Marketing", "Supervisor / Manager", "Student / Job Seeker"]
ROLE_P = [0.17, 0.12, 0.14, 0.07, 0.14, 0.12, 0.14, 0.10]
COUNTRIES = ["Armenia", "Georgia", "Russia", "Iran", "UAE", "Kazakhstan", "Other"]
COUNTRY_P = [0.55, 0.10, 0.10, 0.08, 0.06, 0.04, 0.07]


def generate_elearning(n_learners=4200, start="2020-09-01", end="2025-11-30", seed=SEED):
    rng = np.random.default_rng(seed + 1)
    courses = pd.DataFrame(COURSES, columns=["course_id", "title", "category", "level",
                                             "n_modules", "duration_hours", "price_usd"])
    days = pd.date_range(start, end, freq="D")
    # demand grows over time; COVID era pushes online learning early on
    w = np.array([(0.8 + 0.25 * (d.year - 2020)) * (1.2 if d.month in (1, 2, 9, 10) else 1.0) for d in days])
    signup = pd.DatetimeIndex(rng.choice(days, size=n_learners, p=w / w.sum()))
    role = rng.choice(ROLES, size=n_learners, p=ROLE_P)
    exp = np.where(role == "Student / Job Seeker", 0,
                   np.round(rng.gamma(2, 2.2, n_learners), 1))
    learners = pd.DataFrame(dict(
        learner_id=[f"L{i + 1:05d}" for i in range(n_learners)], signup_date=signup.date,
        job_role=role, experience_years=exp, country=rng.choice(COUNTRIES, size=n_learners, p=COUNTRY_P),
        age=np.clip(rng.normal(29, 7, n_learners).round(), 18, 62).astype(int),
        primary_device=rng.choice(["Desktop", "Mobile", "Tablet"], size=n_learners, p=[0.45, 0.47, 0.08]),
        employer_type=np.where(role == "Student / Job Seeker", "None",
                               rng.choice(["Hotel", "Restaurant", "Event Agency", "Tour Operator"],
                                          size=n_learners, p=[0.5, 0.2, 0.2, 0.1])),
    ))

    # role -> preferred course categories
    pref = {
        "Front Desk Agent": ["Front Office", "Customer Service", "Languages"],
        "Housekeeping Staff": ["Housekeeping", "Compliance", "Customer Service"],
        "F&B Server": ["F&B", "Customer Service", "Compliance"],
        "Chef / Kitchen Staff": ["F&B", "Compliance"],
        "Event Coordinator": ["Events & MICE", "Revenue & Sales", "Languages"],
        "Sales & Marketing": ["Revenue & Sales", "Events & MICE", "Languages"],
        "Supervisor / Manager": ["Leadership", "Revenue & Sales", "Events & MICE"],
        "Student / Job Seeker": ["Front Office", "F&B", "Languages", "Customer Service"],
    }
    rows = []
    eid = 0
    for lr in learners.itertuples(index=False):
        k = 1 + rng.poisson(1.1)
        cat_ok = courses[courses.category.isin(pref[lr.job_role])]
        pool = cat_ok if rng.random() < 0.75 else courses
        chosen = pool.sample(n=min(k, len(pool)), random_state=int(rng.integers(1e9)))
        t0 = pd.Timestamp(lr.signup_date)
        for c in chosen.itertuples(index=False):
            eid += 1
            enroll = t0 + pd.Timedelta(days=int(rng.exponential(40)))
            if enroll > pd.Timestamp(end):
                continue
            payment = ("Employer-sponsored" if lr.employer_type != "None" and rng.random() < 0.45
                       else rng.choice(["Self-paid", "Scholarship"], p=[0.85, 0.15]))
            days_to_first = int(rng.exponential(2.5))
            logins_w1 = int(rng.poisson(3.2 if lr.primary_device == "Desktop" else 2.4))
            session_min = float(np.round(rng.lognormal(np.log(22 if lr.primary_device == "Desktop" else 13), 0.45), 1))
            quiz1 = float(np.clip(rng.normal(72 + 1.2 * min(lr.experience_years, 10)
                                             - 6 * (c.level == "Advanced"), 13), 0, 100).round(1))
            forum = int(rng.poisson(0.8))
            # ---- true dropout mechanism (hidden from the model) ----
            z = (-0.35
                 + 0.035 * c.duration_hours
                 - 0.55 * (payment == "Employer-sponsored")
                 - 0.25 * (payment == "Scholarship")
                 - 0.40 * np.log1p(logins_w1)
                 + 0.13 * days_to_first
                 - 0.030 * (quiz1 - 70)
                 - 0.025 * session_min
                 - 0.35 * np.log1p(forum)
                 + 0.30 * (lr.primary_device == "Mobile")
                 - 0.05 * min(lr.experience_years, 10)
                 + 0.25 * (c.level == "Advanced")
                 + rng.normal(0, 0.6))
            dropped = rng.random() < _sigmoid(z)
            if dropped:
                modules_done = int(rng.integers(0, max(1, int(c.n_modules * 0.7))))
                final = np.nan
            else:
                modules_done = c.n_modules
                final = float(np.clip(rng.normal(0.6 * quiz1 + 32, 8), 40, 100).round(1))
            rows.append(dict(
                enrollment_id=f"E{eid:06d}", learner_id=lr.learner_id, course_id=c.course_id,
                enroll_date=enroll.date(), payment_type=payment, days_to_first_login=days_to_first,
                logins_first_week=logins_w1, avg_session_minutes_first_week=session_min,
                first_quiz_score=quiz1, forum_posts_first_week=forum,
                modules_completed=modules_done, completed=int(not dropped), dropped_out=int(dropped),
                final_score=final, satisfaction_rating=(np.nan if dropped else int(np.clip(round(rng.normal(4.3, 0.7)), 1, 5))),
            ))
    enrollments = pd.DataFrame(rows)
    return courses, learners, enrollments


def main():
    events = generate_events()
    courses, learners, enrollments = generate_elearning()
    events.to_csv(SYNTHETIC / "events.csv", index=False)
    courses.to_csv(SYNTHETIC / "elearning_courses.csv", index=False)
    learners.to_csv(SYNTHETIC / "elearning_learners.csv", index=False)
    enrollments.to_csv(SYNTHETIC / "elearning_enrollments.csv", index=False)
    print(f"events: {len(events):,} | courses: {len(courses)} | learners: {len(learners):,} "
          f"| enrollments: {len(enrollments):,} (dropout rate {enrollments.dropped_out.mean():.1%})")


if __name__ == "__main__":
    main()
