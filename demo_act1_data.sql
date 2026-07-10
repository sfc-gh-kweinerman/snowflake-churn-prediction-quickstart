-- ============================================================
-- CHURN PREDICTION DEMO - Act 1: The Data
-- Credit Union | PIGEON_CALCUTTA.CHURN_DEMO
-- ============================================================

USE ROLE ACCOUNTADMIN;
USE DATABASE PIGEON_CALCUTTA;
USE SCHEMA CHURN_DEMO;
USE WAREHOUSE DEMO_WH;

-- "This is shaped like your core banking data — members, transactions, logins, products, service history."

-- Member profiles (5,000 members, ~15% churned)
SELECT * FROM MEMBERS LIMIT 20;

-- Transaction volume
SELECT COUNT(*) as TOTAL_TRANSACTIONS FROM TRANSACTIONS;

-- Table overview
SELECT 'MEMBERS' as TABLE_NAME, COUNT(*) as ROW_COUNT FROM MEMBERS
UNION ALL SELECT 'TRANSACTIONS', COUNT(*) FROM TRANSACTIONS
UNION ALL SELECT 'DIGITAL_ACTIVITY', COUNT(*) FROM DIGITAL_ACTIVITY
UNION ALL SELECT 'PRODUCT_HOLDINGS', COUNT(*) FROM PRODUCT_HOLDINGS
UNION ALL SELECT 'SERVICE_INTERACTIONS', COUNT(*) FROM SERVICE_INTERACTIONS;

-- Sample transactions for a single member (shows deposit/withdrawal pattern)
SELECT TXN_DATE, TXN_TYPE, AMOUNT, CHANNEL, RUNNING_BALANCE
FROM TRANSACTIONS
WHERE MEMBER_ID = 'M00001'
ORDER BY TXN_DATE DESC
LIMIT 20;
