"""
PySpark Large Dataset Analysis - Demonstrating Scalability
==========================================================

This script demonstrates PySpark's ability to handle and analyze large datasets
efficiently using distributed computing. It includes:
- Data generation at scale
- Data transformations and cleaning
- Aggregations and analytics
- Performance monitoring
- Optimization techniques
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, sum, avg, count, max, min, concat_ws, 
    year, month, dayofmonth, regexp_replace, 
    coalesce, when, round as spark_round
)
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, TimestampType
from datetime import datetime, timedelta
import random
import time


class PySparkAnalysis:
    """
    A class to demonstrate PySpark's scalability for large dataset analysis
    """
    
    def __init__(self, app_name="LargeDatasetAnalysis", cores=4):
        """
        Initialize Spark Session with optimized configurations
        
        Args:
            app_name: Name of the Spark application
            cores: Number of cores to use
        """
        self.spark = SparkSession.builder \
            .appName(app_name) \
            .master(f"local[{cores}]") \
            .config("spark.sql.adaptive.enabled", "true") \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .config("spark.sql.shuffle.partitions", "200") \
            .config("spark.default.parallelism", "200") \
            .getOrCreate()
        
        # Set log level to reduce verbosity
        self.spark.sparkContext.setLogLevel("WARN")
        print(f"✓ Spark Session initialized with {cores} cores")
    
    def generate_large_dataset(self, num_records=1_000_000, num_partitions=50):
        """
        Generate a large synthetic dataset for analysis
        
        Args:
            num_records: Total number of records to generate
            num_partitions: Number of partitions to distribute data across
            
        Returns:
            DataFrame: Generated dataset
        """
        print(f"\n📊 Generating {num_records:,} synthetic records...")
        start_time = time.time()
        
        def generate_data(partition_id):
            """Generator function for creating data partitions"""
            random.seed(partition_id)
            records_per_partition = num_records // num_partitions
            
            for i in range(records_per_partition):
                user_id = f"user_{random.randint(1000, 50000)}"
                transaction_id = f"txn_{partition_id}_{i}"
                amount = round(random.uniform(10, 5000), 2)
                category = random.choice(["Electronics", "Groceries", "Clothing", "Entertainment", "Travel"])
                region = random.choice(["North", "South", "East", "West", "Central"])
                timestamp = datetime.now() - timedelta(days=random.randint(0, 365))
                status = random.choice(["Completed", "Pending", "Failed"])
                
                yield (user_id, transaction_id, amount, category, region, timestamp.isoformat(), status)
        
        # Create schema for the dataset
        schema = StructType([
            StructField("user_id", StringType(), True),
            StructField("transaction_id", StringType(), True),
            StructField("amount", DoubleType(), True),
            StructField("category", StringType(), True),
            StructField("region", StringType(), True),
            StructField("timestamp", StringType(), True),
            StructField("status", StringType(), True),
        ])
        
        # Generate RDD and convert to DataFrame
        rdd = self.spark.sparkContext.parallelize(
            range(num_partitions), 
            numPartitions=num_partitions
        ).flatMap(generate_data)
        
        df = self.spark.createDataFrame(rdd, schema=schema)
        
        elapsed = time.time() - start_time
        row_count = df.count()
        print(f"✓ Generated {row_count:,} records in {elapsed:.2f} seconds")
        print(f"  Partitions: {df.rdd.getNumPartitions()}")
        
        return df
    
    def data_exploration(self, df):
        """
        Explore and display basic statistics about the dataset
        
        Args:
            df: Input DataFrame
        """
        print(f"\n🔍 Dataset Exploration")
        print(f"  Schema: {df.schema}")
        print(f"  Total Records: {df.count():,}")
        print(f"  Memory Usage: {df.rdd.map(lambda x: len(str(x))).sum() / (1024*1024):.2f} MB")
        print(f"\n  First 5 rows:")
        df.show(5)
        
        print(f"\n  Data Types:")
        df.printSchema()
    
    def data_cleaning(self, df):
        """
        Clean and preprocess the dataset
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame: Cleaned dataset
        """
        print(f"\n🧹 Data Cleaning & Preprocessing")
        start_time = time.time()
        
        # Remove rows with null values
        df_clean = df.dropna()
        
        # Remove failed transactions for analysis
        df_clean = df_clean.filter(col("status") != "Failed")
        
        # Convert timestamp to proper format
        from pyspark.sql.functions import to_timestamp
        df_clean = df_clean.withColumn(
            "timestamp", 
            to_timestamp(col("timestamp"))
        )
        
        # Add derived columns
        df_clean = df_clean \
            .withColumn("year", year(col("timestamp"))) \
            .withColumn("month", month(col("timestamp"))) \
            .withColumn("day", dayofmonth(col("timestamp"))) \
            .withColumn("amount_category", 
                       when(col("amount") < 50, "Low")
                       .when(col("amount") < 500, "Medium")
                       .otherwise("High"))
        
        elapsed = time.time() - start_time
        cleaned_count = df_clean.count()
        
        print(f"✓ Data cleaning completed in {elapsed:.2f} seconds")
        print(f"  Records after cleaning: {cleaned_count:,}")
        print(f"  Rows removed: {df.count() - cleaned_count:,}")
        
        return df_clean
    
    def aggregate_analysis(self, df):
        """
        Perform aggregation analysis on the dataset
        
        Args:
            df: Input DataFrame
            
        Returns:
            dict: Analysis results
        """
        print(f"\n📈 Aggregation Analysis")
        start_time = time.time()
        
        # Global statistics
        global_stats = df.agg(
            count("transaction_id").alias("total_transactions"),
            sum("amount").alias("total_amount"),
            avg("amount").alias("avg_amount"),
            min("amount").alias("min_amount"),
            max("amount").alias("max_amount")
        ).collect()[0]
        
        print(f"✓ Global Statistics:")
        print(f"  Total Transactions: {global_stats.total_transactions:,}")
        print(f"  Total Amount: ${global_stats.total_amount:,.2f}")
        print(f"  Average Amount: ${global_stats.avg_amount:,.2f}")
        print(f"  Min Amount: ${global_stats.min_amount:,.2f}")
        print(f"  Max Amount: ${global_stats.max_amount:,.2f}")
        
        # Analysis by category
        print(f"\n✓ Analysis by Category:")
        category_analysis = df.groupBy("category").agg(
            count("transaction_id").alias("count"),
            sum("amount").alias("total"),
            spark_round(avg("amount"), 2).alias("avg")
        ).orderBy(col("total").desc())
        category_analysis.show()
        
        # Analysis by region
        print(f"\n✓ Analysis by Region:")
        region_analysis = df.groupBy("region").agg(
            count("transaction_id").alias("count"),
            sum("amount").alias("total"),
            spark_round(avg("amount"), 2).alias("avg")
        ).orderBy(col("total").desc())
        region_analysis.show()
        
        # Analysis by amount category
        print(f"\n✓ Analysis by Amount Category:")
        amount_category_analysis = df.groupBy("amount_category").agg(
            count("transaction_id").alias("count"),
            spark_round(avg("amount"), 2).alias("avg_amount")
        )
        amount_category_analysis.show()
        
        elapsed = time.time() - start_time
        print(f"\n✓ Aggregation completed in {elapsed:.2f} seconds")
        
        return {
            "global_stats": global_stats,
            "category_analysis": category_analysis,
            "region_analysis": region_analysis
        }
    
    def advanced_transformations(self, df):
        """
        Perform advanced transformations using window functions and joins
        
        Args:
            df: Input DataFrame
        """
        print(f"\n🔄 Advanced Transformations")
        start_time = time.time()
        
        from pyspark.sql.window import Window
        from pyspark.sql.functions import row_number, rank, dense_rank
        
        # Window function: Rank transactions by amount within each category
        window_spec = Window.partitionBy("category").orderBy(col("amount").desc())
        
        df_ranked = df.withColumn(
            "amount_rank", 
            rank().over(window_spec)
        ).filter(col("amount_rank") <= 5)  # Top 5 per category
        
        print(f"✓ Top 5 transactions by amount in each category:")
        df_ranked.select(
            "category", "amount", "amount_rank", "transaction_id"
        ).orderBy("category", "amount_rank").show(20)
        
        elapsed = time.time() - start_time
        print(f"\n✓ Advanced transformations completed in {elapsed:.2f} seconds")
    
    def performance_optimization(self, df):
        """
        Demonstrate performance optimization techniques
        
        Args:
            df: Input DataFrame
        """
        print(f"\n⚡ Performance Optimization Techniques")
        
        # 1. Partitioning
        print(f"\n✓ Partitioning Strategy:")
        df_partitioned = df.repartition(50, "region")
        print(f"  Original partitions: {df.rdd.getNumPartitions()}")
        print(f"  Optimized partitions: {df_partitioned.rdd.getNumPartitions()}")
        
        # 2. Caching
        print(f"\n✓ Caching (for repeated operations):")
        df_partitioned.cache()
        print(f"  DataFrame cached for faster repeated access")
        
        # 3. Columnar projection
        print(f"\n✓ Columnar Projection (selecting only needed columns):")
        df_projected = df_partitioned.select("category", "amount", "region")
        print(f"  Original columns: {len(df.columns)}")
        print(f"  Projected columns: {len(df_projected.columns)}")
        print(f"  Memory savings: ~{(1 - len(df_projected.columns)/len(df.columns))*100:.1f}%")
        
        # 4. Filtering early
        print(f"\n✓ Early Filtering (push-down predicate):")
        df_filtered = df_partitioned.filter(col("amount") > 100)
        print(f"  Original rows: {df.count():,}")
        print(f"  Filtered rows: {df_filtered.count():,}")
        
        # 5. Broadcast join (for small tables)
        print(f"\n✓ Broadcast Join (for joining with small tables):")
        small_lookup = self.spark.createDataFrame(
            [("Electronics", "High-Value"), ("Groceries", "Daily"), 
             ("Clothing", "Seasonal"), ("Entertainment", "Leisure"), ("Travel", "Special")],
            ["category", "category_type"]
        )
        
        from pyspark.sql.functions import broadcast
        df_joined = df_partitioned.join(
            broadcast(small_lookup),
            "category",
            "left"
        )
        print(f"  Join completed with optimized broadcast strategy")
        df_joined.select("category", "category_type", "amount").show(5)
    
    def save_results(self, df, output_path="results"):
        """
        Save analysis results to disk
        
        Args:
            df: DataFrame to save
            output_path: Path to save results
        """
        print(f"\n💾 Saving Results")
        start_time = time.time()
        
        # Save as Parquet (columnar format, highly efficient)
        df.write.mode("overwrite").parquet(f"{output_path}/parquet")
        
        # Save summary statistics as CSV
        summary = df.agg(
            count("*").alias("total_records"),
            sum("amount").alias("total_amount"),
            spark_round(avg("amount"), 2).alias("avg_amount")
        )
        summary.write.mode("overwrite").csv(f"{output_path}/summary", header=True)
        
        elapsed = time.time() - start_time
        print(f"✓ Results saved in {elapsed:.2f} seconds")
        print(f"  Parquet format: {output_path}/parquet")
        print(f"  Summary CSV: {output_path}/summary")
    
    def run_full_analysis(self, num_records=1_000_000):
        """
        Execute the complete analysis pipeline
        
        Args:
            num_records: Number of records to analyze
        """
        print("=" * 70)
        print("PySpark Large Dataset Analysis - Complete Pipeline")
        print("=" * 70)
        
        total_start = time.time()
        
        # Pipeline steps
        df = self.generate_large_dataset(num_records)
        self.data_exploration(df)
        df_clean = self.data_cleaning(df)
        self.aggregate_analysis(df_clean)
        self.advanced_transformations(df_clean)
        self.performance_optimization(df_clean)
        self.save_results(df_clean)
        
        total_elapsed = time.time() - total_start
        print("\n" + "=" * 70)
        print(f"✓ Complete analysis finished in {total_elapsed:.2f} seconds")
        print("=" * 70)
    
    def stop(self):
        """Stop the Spark session"""
        self.spark.stop()
        print("\n✓ Spark session stopped")


def main():
    """Main entry point"""
    # Initialize analyzer
    analyzer = PySparkAnalysis(app_name="LargeDatasetAnalysis", cores=4)
    
    try:
        # Run full analysis pipeline
        # Adjust num_records based on your system's resources
        analyzer.run_full_analysis(num_records=1_000_000)  # 1 million records
        
    finally:
        # Clean up
        analyzer.stop()


if __name__ == "__main__":
    main()# task-1
