**This is synthetic (simulated) data.** No real company or personal records are included. The tables were created with a Python generator (`generate_synthetic_data.py`, included in this dataset) for a data science portfolio project about BAHAR HOSPITALITY CENTER LLC, a company in Yerevan, Armenia that works in hospitality services, events and exhibitions, and e-learning for hospitality staff. The company name is used with permission. The company's real operational data is confidential, so none of the numbers here are its real figures.

## Files

| File | Rows | What one row is |
|---|---|---|
| `events.csv` | 665 | one event, conference, exhibition or trade fair (Apr 2019 to Dec 2025) |
| `elearning_courses.csv` | 12 | one online course for hospitality and event staff |
| `elearning_learners.csv` | 4,200 | one learner on the e-learning platform |
| `elearning_enrollments.csv` | 8,156 | one learner enrolled in one course (Sep 2020 to Nov 2025) |

Join keys: `elearning_enrollments.course_id` -> `elearning_courses.course_id`, and `elearning_enrollments.learner_id` -> `elearning_learners.learner_id`.

## How the data was generated

All assumptions are constants at the top of `generate_synthetic_data.py`, and the random seed is 42. Running the script reproduces these files exactly.

**Events**
- Event dates follow a monthly seasonality for Yerevan (busy in spring and autumn, quiet in January and August), skip Armenian public holidays, and have fewer events on Sundays.
- A yearly factor models the COVID-19 drop (2020-21) and growth after 2022. During COVID more events are online or hybrid.
- Six event types (Conference, Exhibition, Trade Fair, Corporate Event, Gala & Banquet, Training Workshop) each have their own size distribution (lognormal), duration, ticket price and international share.
- Show-up rate depends on marketing spend per registrant, booking lead time and format, plus noise. Revenue is client fee + tickets + sponsorship + exhibitor booths. Cost is venue + catering + staff + marketing + production.
- `hotel_room_nights_generated` = attendees x international share x duration x a random factor (0 for online events).

**E-learning**
- 12 fixed courses. Learners get a job role, experience, country, age, device and employer type. Each learner enrolls in 1 or more courses, mostly in categories that fit their role.
- First-week activity (days to first login, logins, session length, first quiz score, forum posts) is drawn from simple distributions that depend on device and experience.
- Dropout is drawn from a logistic formula of course length, payment type, first-week activity, device, experience and course level, plus normal noise. A model trained on this data can only rediscover these rules.

## Known quirks
- In `elearning_learners.csv` the value `None` in `employer_type` means "no employer" (students and job seekers). pandas reads it as missing by default, so use `keep_default_na=False` or fill it with "None".
- `final_score` and `satisfaction_rating` are empty for learners who dropped out.
- `modules_completed`, `completed`, `final_score` and `satisfaction_rating` are only known at the end of a course. Do not use them as features for a dropout model.

## Suggested uses
- Practice EDA, KPI reporting and dashboards for an events business.
- Build an early-warning dropout model using only first-week features, with a time-based split.
- Combine with the public [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) dataset for a full hospitality analytics project. Example notebook: "Hotel cancellations, events and e-learning".

Full project (code, demand forecast, dashboard, API): https://github.com/alishadabi98/hospitality-events-intelligence

Author: Ali Shadabi
