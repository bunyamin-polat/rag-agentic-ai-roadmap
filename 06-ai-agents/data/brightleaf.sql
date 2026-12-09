-- Brightleaf: a made-up company database for the Stage 6 SQL agent. All names are made up.

CREATE TABLE teams (
    name TEXT PRIMARY KEY,
    floor INTEGER NOT NULL,
    lead TEXT NOT NULL            -- the first name of the team lead (employees.name)
);

CREATE TABLE employees (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,    -- first name
    team TEXT NOT NULL REFERENCES teams(name),
    role TEXT NOT NULL,
    city TEXT NOT NULL,
    start_date TEXT NOT NULL      -- YYYY-MM-DD
);

CREATE TABLE projects (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    team TEXT NOT NULL REFERENCES teams(name),
    status TEXT NOT NULL CHECK (status IN ('planned', 'active', 'done')),
    budget_eur INTEGER NOT NULL,
    start_date TEXT NOT NULL,
    due_date TEXT NOT NULL
);

CREATE TABLE assignments (
    project_id INTEGER NOT NULL REFERENCES projects(id),
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    hours_per_week INTEGER NOT NULL,
    PRIMARY KEY (project_id, employee_id)
);

CREATE TABLE vacations (
    id INTEGER PRIMARY KEY,
    employee_id INTEGER NOT NULL REFERENCES employees(id),
    start_date TEXT NOT NULL,
    days INTEGER NOT NULL         -- working days
);

INSERT INTO teams VALUES
    ('Product', 3, 'Mia'),
    ('Engineering', 2, 'Omar'),
    ('Marketing', 4, 'Priya'),
    ('Support', 1, 'Tom'),
    ('Finance', 4, 'Hana');

INSERT INTO employees VALUES
    (1, 'Mia', 'Product', 'Product lead', 'Hamburg', '2021-03-01'),
    (2, 'Jonas', 'Engineering', 'Backend developer', 'Berlin', '2022-09-15'),
    (3, 'Priya', 'Marketing', 'Marketing lead', 'Hamburg', '2020-01-10'),
    (4, 'Tom', 'Support', 'Support lead', 'Leipzig', '2019-06-01'),
    (5, 'Lena', 'Support', 'Support agent', 'Leipzig', '2023-02-01'),
    (6, 'Omar', 'Engineering', 'Engineering lead', 'Berlin', '2018-11-05'),
    (7, 'Sofia', 'Engineering', 'Mobile developer', 'Berlin', '2024-04-02'),
    (8, 'Ken', 'Engineering', 'Data engineer', 'Hamburg', '2021-08-23'),
    (9, 'Ada', 'Product', 'Designer', 'Hamburg', '2022-01-17'),
    (10, 'Luis', 'Marketing', 'Content writer', 'Berlin', '2023-10-09'),
    (11, 'Nora', 'Support', 'Support agent', 'Leipzig', '2024-07-01'),
    (12, 'Hana', 'Finance', 'Finance lead', 'Hamburg', '2019-02-11'),
    (13, 'Ben', 'Finance', 'Accountant', 'Hamburg', '2025-01-06'),
    (14, 'Ravi', 'Engineering', 'Frontend developer', 'Berlin', '2025-03-03'),
    (15, 'Elif', 'Product', 'Product manager', 'Berlin', '2024-09-16');

INSERT INTO projects VALUES
    (1, 'Brightleaf Go', 'Engineering', 'active', 180000, '2025-09-01', '2026-03-09'),
    (2, 'LeafSync', 'Engineering', 'active', 95000, '2025-11-01', '2026-05-29'),
    (3, 'Help center', 'Support', 'active', 40000, '2026-01-12', '2026-04-30'),
    (4, 'Spring campaign', 'Marketing', 'done', 60000, '2025-12-01', '2026-03-31'),
    (5, 'New pricing', 'Product', 'planned', 30000, '2026-04-01', '2026-07-31'),
    (6, 'Budget tool', 'Finance', 'active', 25000, '2026-02-02', '2026-06-30'),
    (7, 'Onboarding videos', 'Marketing', 'active', 35000, '2026-02-16', '2026-05-15');

INSERT INTO assignments VALUES
    (1, 2, 30), (1, 6, 20), (1, 7, 35), (1, 14, 30), (1, 1, 10), (1, 9, 15),
    (2, 2, 10), (2, 8, 35), (2, 6, 10), (2, 15, 20),
    (3, 4, 15), (3, 5, 25), (3, 11, 25), (3, 10, 10),
    (4, 3, 25), (4, 10, 20),
    (5, 1, 15), (5, 15, 10), (5, 12, 5),
    (6, 12, 20), (6, 13, 30), (6, 8, 5),
    (7, 3, 10), (7, 10, 10), (7, 9, 10), (7, 5, 5);

INSERT INTO vacations VALUES
    (1, 1, '2026-02-16', 5), (2, 2, '2026-01-05', 3), (3, 2, '2026-04-07', 5),
    (4, 3, '2026-03-02', 10), (5, 4, '2026-05-18', 5), (6, 5, '2026-02-23', 2),
    (7, 6, '2026-04-13', 5), (8, 6, '2026-06-01', 10), (9, 7, '2026-03-16', 3),
    (10, 8, '2026-05-04', 4), (11, 9, '2026-01-26', 5), (12, 10, '2026-06-15', 8),
    (13, 11, '2026-04-20', 3), (14, 12, '2026-03-23', 6), (15, 13, '2026-05-25', 2),
    (16, 14, '2026-06-08', 5), (17, 15, '2026-02-09', 4), (18, 3, '2026-06-22', 4);
