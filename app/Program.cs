using Npgsql;

namespace KumoExample;

// ===========================================================================
// Kumo Engine demo, .NET consumer
//
// This console app is a thin "business application" over the predictions that
// the Kumo Engine service writes to PostgreSQL:
//    1. connect to PostgreSQL (source of truth for users + orders)
//    2. show the current data volumes
//    3. wait for the `predictions` table to be populated
//    4. print the predicted "will order in the next 30 days" probabilities
// ===========================================================================
internal static class Program
{
    private static async Task<int> Main()
    {
        Console.OutputEncoding = System.Text.Encoding.UTF8;
        Console.WriteLine("=== Kumo Engine demo (.NET consumer) ===");

        var csb = new NpgsqlConnectionStringBuilder
        {
            Host = Env("PGHOST", "postgres"),
            Port = int.Parse(Env("PGPORT", "5432")),
            Username = Env("PGUSER", "kumo"),
            Password = Env("PGPASSWORD", "kumo"),
            Database = Env("PGDATABASE", "kumo_example"),
            Pooling = true,
            MaxPoolSize = 10,
        };

        Console.WriteLine($"PostgreSQL: {csb.Host}:{csb.Port}/{csb.Database}");

        await using var conn = new NpgsqlConnection(csb.ConnectionString);
        await conn.OpenAsync();
        Console.WriteLine("Connected to PostgreSQL.");

        await PrintDataSummaryAsync(conn);

        int predictionRows = await WaitForPredictionsAsync(conn, attempts: 120,
            delay: TimeSpan.FromSeconds(5));
        if (predictionRows == 0)
        {
            Console.Error.WriteLine(
                "No predictions appeared in time. Did the 'kumo' service finish?");
            return 1;
        }

        await PrintPredictionsAsync(conn);
        Console.WriteLine("Done.");
        return 0;
    }

    private static string Env(string key, string fallback) =>
        Environment.GetEnvironmentVariable(key) is { Length: > 0 } value ? value : fallback;

    private static async Task PrintDataSummaryAsync(NpgsqlConnection conn)
    {
        await using var cmd = new NpgsqlCommand(
            "SELECT (SELECT count(*) FROM users)::bigint, (SELECT count(*) FROM orders)::bigint",
            conn);
        await using var reader = await cmd.ExecuteReaderAsync();
        await reader.ReadAsync();
        Console.WriteLine($"Source data: {reader.GetInt64(0)} users, {reader.GetInt64(1)} orders.");
    }

    private static async Task<int> WaitForPredictionsAsync(
        NpgsqlConnection conn, int attempts, TimeSpan delay)
    {
        for (int i = 1; i <= attempts; i++)
        {
            await using var cmd = new NpgsqlCommand("SELECT count(*)::int FROM predictions", conn);
            int count = (int)(await cmd.ExecuteScalarAsync() ?? 0);
            if (count > 0)
            {
                Console.WriteLine($"Predictions ready ({count} rows).");
                return count;
            }
            Console.WriteLine($"Waiting for predictions... ({i}/{attempts})");
            await Task.Delay(delay);
        }
        return 0;
    }

    private static async Task PrintPredictionsAsync(NpgsqlConnection conn)
    {
        const string sql = """
            SELECT u.user_id, u.country, u.age, u.is_vip,
                   p.target_pred, p.true_prob, p.false_prob, p.prediction_time
            FROM predictions p
            JOIN users u USING (user_id)
            ORDER BY p.true_prob DESC;
            """;

        List<(int Id, string Country, int Age, bool Vip,
          bool Pred, double TrueProb, double FalseProb, DateTime At)> rows = [];

        await using (var cmd = new NpgsqlCommand(sql, conn))
        await using (var reader = await cmd.ExecuteReaderAsync())
        {
            while (await reader.ReadAsync())
            {
                rows.Add((
                    reader.GetInt32(0),
                    reader.GetString(1),
                    reader.GetInt32(2),
                    reader.GetBoolean(3),
                    reader.GetBoolean(4),
                    reader.GetDouble(5),
                    reader.GetDouble(6),
                    reader.GetDateTime(7)
                ));
            }
        }

        if (rows.Count == 0)
        {
            Console.WriteLine("No predictions found.");
            return;
        }

        int predictedTrue = rows.Count(r => r.Pred);
        var anchor = rows.Max(r => r.At);

        Console.WriteLine();
        Console.WriteLine($"Predicted to order in the next 30 days: {predictedTrue} of {rows.Count} users.");
        Console.WriteLine($"Prediction anchor (latest order_time): {anchor:yyyy-MM-dd HH:mm:ss}");
        Console.WriteLine();
        Console.WriteLine("Top 20 users most likely to order in the next 30 days:");
        Console.WriteLine("  {0,8} {1,4} {2,3} {3,5} {4,8} {5,8} {6,8}",
            "user_id", "age", "vip", "pred", "true%", "false%", "country");

        foreach (var r in rows.Take(20))
        {
            Console.WriteLine("  {0,8} {1,4} {2,3} {3,5} {4,8:P0} {5,8:P0} {6,8}",
                r.Id, r.Age, r.Vip ? "yes" : "no", r.Pred, r.TrueProb, r.FalseProb, r.Country);
        }
    }
}