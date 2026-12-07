-- SQL showcase (SQLite dialect): joins, CTEs, window functions, cohorts, ranking.

-- Q1. Monthly revenue, profit and month-over-month growth (window function: LAG)
WITH line AS (
    SELECT substr(o.order_date,1,7) AS month,
           i.quantity * p.unit_price * (1 - o.discount_pct/100.0) AS revenue,
           i.quantity * (p.unit_price * (1 - o.discount_pct/100.0) - p.unit_cost) AS profit
    FROM fact_order_items i
    JOIN fact_orders o  ON o.order_id = i.order_id
    JOIN dim_product p  ON p.product_id = i.product_id
    WHERE o.status = 'Delivered'
), monthly AS (
    SELECT month, ROUND(SUM(revenue),0) AS revenue, ROUND(SUM(profit),0) AS profit
    FROM line GROUP BY month
)
SELECT month, revenue, profit,
       ROUND(100.0*(revenue - LAG(revenue) OVER (ORDER BY month)) / LAG(revenue) OVER (ORDER BY month),1) AS mom_growth_pct
FROM monthly ORDER BY month;

-- Q2. Top 3 products in each category by revenue (window function: RANK)
WITH prod_rev AS (
    SELECT p.category, p.sku,
           SUM(i.quantity * p.unit_price) AS revenue
    FROM fact_order_items i JOIN dim_product p USING(product_id)
    GROUP BY p.category, p.sku
), ranked AS (
    SELECT *, RANK() OVER (PARTITION BY category ORDER BY revenue DESC) AS rnk FROM prod_rev
)
SELECT category, sku, ROUND(revenue,0) AS revenue, rnk FROM ranked WHERE rnk <= 3 ORDER BY category, rnk;

-- Q3. Return and cancellation rate by channel
SELECT channel,
       COUNT(*) AS orders,
       ROUND(100.0*SUM(status='Returned')/COUNT(*),2)  AS return_rate_pct,
       ROUND(100.0*SUM(status='Cancelled')/COUNT(*),2) AS cancel_rate_pct
FROM fact_orders GROUP BY channel ORDER BY orders DESC;

-- Q4. Customer cohort retention: share of each signup-month cohort that ordered in later months
WITH cohort AS (
    SELECT customer_id, substr(signup_date,1,7) AS cohort_month FROM dim_customer
), activity AS (
    SELECT DISTINCT customer_id, substr(order_date,1,7) AS order_month FROM fact_orders
)
SELECT c.cohort_month,
       COUNT(DISTINCT c.customer_id) AS cohort_size,
       COUNT(DISTINCT CASE WHEN a.order_month > c.cohort_month THEN a.customer_id END) AS returned_later,
       ROUND(100.0*COUNT(DISTINCT CASE WHEN a.order_month > c.cohort_month THEN a.customer_id END)
             / COUNT(DISTINCT c.customer_id),1) AS retention_pct
FROM cohort c LEFT JOIN activity a USING(customer_id)
GROUP BY c.cohort_month ORDER BY c.cohort_month LIMIT 12;

-- Q5. Pareto: customers generating 80% of revenue (cumulative window SUM)
WITH cust AS (
    SELECT o.customer_id, SUM(i.quantity * p.unit_price * (1 - o.discount_pct/100.0)) AS revenue
    FROM fact_orders o JOIN fact_order_items i USING(order_id) JOIN dim_product p USING(product_id)
    GROUP BY o.customer_id
), cum AS (
    SELECT customer_id, revenue,
           SUM(revenue) OVER (ORDER BY revenue DESC) * 1.0 / SUM(revenue) OVER () AS cum_share
    FROM cust
)
SELECT COUNT(*) AS customers_for_80pct,
       (SELECT COUNT(*) FROM cust) AS total_customers FROM cum WHERE cum_share <= 0.8;

-- Q6. Basket analysis: most common product-category pairs in the same order (self-join)
SELECT a.category AS cat_a, b.category AS cat_b, COUNT(*) AS together
FROM (SELECT DISTINCT i.order_id, p.category FROM fact_order_items i JOIN dim_product p USING(product_id)) a
JOIN (SELECT DISTINCT i.order_id, p.category FROM fact_order_items i JOIN dim_product p USING(product_id)) b
  ON a.order_id = b.order_id AND a.category < b.category
GROUP BY 1,2 ORDER BY together DESC LIMIT 10;
