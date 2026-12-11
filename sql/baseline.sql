TRUNCATE truth.adult, truth.bank;

INSERT INTO truth.adult (row_id, split, age, workclass, fnlwgt, education, education_num,
                         marital_status, occupation, relationship, race, sex, capital_gain,
                         capital_loss, hours_per_week, native_country, label)
SELECT DISTINCT ON (age, workclass, fnlwgt, education, education_num, marital_status, occupation,
                    relationship, race, sex, capital_gain, capital_loss, hours_per_week,
                    native_country, label)
       raw_id, split, age, workclass, fnlwgt, education, education_num, marital_status, occupation,
       relationship, race, sex, capital_gain, capital_loss, hours_per_week, native_country, label
FROM (
    SELECT raw_id,
           CASE source_file WHEN 'adult.data' THEN 'train' ELSE 'test' END AS split,
           trim(age)::smallint AS age,
           trim(workclass) AS workclass,
           trim(fnlwgt)::integer AS fnlwgt,
           trim(education) AS education,
           trim(education_num)::smallint AS education_num,
           trim(marital_status) AS marital_status,
           trim(occupation) AS occupation,
           trim(relationship) AS relationship,
           trim(race) AS race,
           trim(sex) AS sex,
           trim(capital_gain)::integer AS capital_gain,
           trim(capital_loss)::integer AS capital_loss,
           trim(hours_per_week)::smallint AS hours_per_week,
           trim(native_country) AS native_country,
           rtrim(trim(income), '.') = '>50K' AS label
    FROM raw.adult
    WHERE '?' NOT IN (trim(workclass), trim(education), trim(marital_status), trim(occupation),
                      trim(relationship), trim(race), trim(sex), trim(native_country))
) t
ORDER BY age, workclass, fnlwgt, education, education_num, marital_status, occupation, relationship,
         race, sex, capital_gain, capital_loss, hours_per_week, native_country, label, raw_id;

INSERT INTO truth.bank (row_id, split, age, job, marital, education, has_default, balance, housing,
                        loan, contact, day, month, campaign, pdays, previous, poutcome, label)
SELECT row_id,
       CASE WHEN row_number() OVER (PARTITION BY label ORDER BY md5(row_id::text)) % 5 = 0
            THEN 'test' ELSE 'train' END,
       age, job, marital, education, has_default, balance, housing, loan, contact, day, month,
       campaign, pdays, previous, poutcome, label
FROM (
    SELECT DISTINCT ON (age, job, marital, education, has_default, balance, housing, loan, contact,
                        day, month, campaign, pdays, previous, poutcome, label)
           raw_id AS row_id, age, job, marital, education, has_default, balance, housing, loan,
           contact, day, month, campaign, pdays, previous, poutcome, label
    FROM (
        SELECT raw_id, age::smallint AS age, job, marital, education, "default" AS has_default,
               balance::integer AS balance, housing, loan, contact, day::smallint AS day, month,
               campaign::smallint AS campaign, pdays::smallint AS pdays,
               previous::smallint AS previous, poutcome, y = 'yes' AS label
        FROM raw.bank
        WHERE job <> 'unknown' AND education <> 'unknown'
    ) c
    ORDER BY age, job, marital, education, has_default, balance, housing, loan, contact, day, month,
             campaign, pdays, previous, poutcome, label, raw_id
) d;
