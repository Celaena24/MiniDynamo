# MiniDynamo

A replicated key-value store inspired by Amazon's Dynamo, built to evaluate consistency, latency, and availability tradeoffs.

Features (planned): consistent hashing with virtual nodes, configurable N/R/W quorums, vector clocks, and failure injection. Each node runs as a separate Python process using asyncio TCP with JSON RPCs and in-memory storage.
