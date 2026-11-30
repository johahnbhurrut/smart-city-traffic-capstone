-- Task 1.1: Verify load (row count, date range, unique hours, total volume)
SELECT 
    COUNT(*) AS total_rows,
    MIN(date_time) AS earliest_timestamp,
    MAX(date_time) AS latest_timestamp,
    COUNT(DISTINCT date_time) AS unique_hours,
    SUM(traffic_volume) AS total_traffic
FROM Traffic_Raw;

-- Task 1.1: Verify load (data types stored correctly)
SELECT 
    typeof(temp), 
    typeof(traffic_volume), 
    COUNT(*)
FROM Traffic_Raw
GROUP BY typeof(temp), typeof(traffic_volume);

-- Task 1.2: Total yearly traffic volume, 2012–2017 
SELECT strftime('%Y', date_time) AS year,
       SUM(volume) AS total_volume
FROM (
    SELECT date_time, MAX(traffic_volume) AS volume
    FROM Traffic_Raw
    GROUP BY date_time
)
WHERE year BETWEEN '2012' AND '2017'
GROUP BY year
ORDER BY year;

-- Task 1.2: Yearly totals, year-on-year change and data coverage
WITH hourly AS (
    SELECT date_time, MAX(traffic_volume) AS volume
    FROM Traffic_Raw
    GROUP BY date_time
),
yearly AS (
    SELECT strftime('%Y', date_time)                   AS year,
           SUM(volume)                                 AS total_volume,
           COUNT(*)                                    AS hours_recorded,
           ROUND(AVG(volume), 1)                       AS avg_per_hour,
           MIN(date_time)                              AS first_record,
           MAX(date_time)                              AS last_record,
           COUNT(DISTINCT strftime('%m', date_time))   AS months_present
    FROM hourly
    WHERE year BETWEEN '2012' AND '2017'
    GROUP BY year
)
SELECT year,
       total_volume,
       total_volume - LAG(total_volume) OVER (ORDER BY year) AS change_vs_prior_year,
       ROUND(100.0 * (total_volume - LAG(total_volume) OVER (ORDER BY year))
             / LAG(total_volume) OVER (ORDER BY year), 1)   AS pct_change,
       hours_recorded,
       ROUND(100.0 * hours_recorded
             / CASE WHEN year IN ('2012', '2016') THEN 8784 ELSE 8760 END, 1) AS pct_of_year_covered,
       avg_per_hour,
       ROUND(100.0 * (avg_per_hour - LAG(avg_per_hour) OVER (ORDER BY year))
             / LAG(avg_per_hour) OVER (ORDER BY year), 1)   AS avg_pct_change,
       first_record,
       last_record,
       months_present
FROM yearly
ORDER BY year;

/* Task 1.2 findings:
Increases: 2013, 2016, 2017. Decreases: 2014, 2015.
Observation 1: Yearly totals track hours recorded, not traffic, because coverage ranges from 23.9% (2012) to 99.5% (2017). Average vehicles per hour corrects for this, and it stays stable at 3,194 to 3,377 across all six years.
Observation 2: Average traffic per hour rose in 2013 (+2.6%) and 2017 (+5.7%). The 2013 rise is measured against only three months of 2012. The 2017 rise compares two mostly complete years, which makes it the strongest evidence of genuine growth. */

-- Task 1.3: Temperature (Celsius) and traffic on New Year's Day and Labor Day, full day
WITH hourly AS (
    SELECT date_time,
           AVG(temp)           AS temp_k,
           MAX(traffic_volume) AS volume
    FROM Traffic_Raw
    GROUP BY date_time
),
holiday_dates AS (
    SELECT DISTINCT holiday, date(date_time) AS day
    FROM Traffic_Raw
    WHERE holiday IN ('New Years Day', 'Labor Day')
)
SELECT d.holiday,
       d.day,
       COUNT(h.date_time)                    AS hours_recorded,
       ROUND(AVG(h.temp_k) - 273.15, 1)      AS avg_temp_c,
       ROUND(MIN(h.temp_k) - 273.15, 1)      AS min_temp_c,
       ROUND(MAX(h.temp_k) - 273.15, 1)      AS max_temp_c,
       ROUND(AVG(h.volume), 0)               AS avg_traffic_per_hour
FROM holiday_dates d
JOIN hourly h ON date(h.date_time) = d.day
GROUP BY d.holiday, d.day
ORDER BY d.holiday, d.day;

/* Task 1.3 findings:
New Year's Day 2015 is missing (January 2015 falls in the data gap) so 2014 is used as substitute.
New Year's Day 2017 was observed on Monday 2 January.
Labor Day cooled each year, 22.2°C (2015) to 21.9°C (2016) to 18.1°C (2017). Traffic however did not follow and fell in 2016 (2,430 to 2,152) with almost no temperature change, and rose in 2017 (2,395) in spite of a 3.8°C drop.
New Year's Day warmed from -18.7°C (2014) to -6.1°C (2016) to -1.3°C (2017) while traffic rose (1,637 to 1,832 to 2,091). However, 2016 recorded only 18 hours and the 2017 holiday was recorded as 2 January, so temperature cannot be isolated as the cause.
Conclusion: the year-on-year temperature changes do not appear relevant to traffic volume. Labor Day traffic moved independently of a 4.1°C cooling, and the New Year's Day rise cannot be attributed to its 17.4°C warming.
*/
