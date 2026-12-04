using Npgsql;

// ===========================================================================
// Kumo Engine demo, .NET web UI
//
// Serves a small dashboard (wwwroot/index.html) that shows the dummy users,
// orders, and the predictions the Kumo Engine service wrote to PostgreSQL.
// The API is read-only; it never mutates data.
// ===========================================================================

var builder = WebApplication.CreateBuilder(args);
var app = builder.Build();

string Env(string key, string fallback) =>
    Environment.GetEnvironmentVariable(key) is { Length: > 0 } value ? value : fallback;

var csb = new NpgsqlConnectionStringBuilder
{
    Host = Env("PGHOST", "postgres"),
    Port = int.Parse(Env("PGPORT", "5432")),
    Username = Env("PGUSER", "kumo"),
    Password = Env("PGPASSWORD", "kumo"),
    Database = Env("PGDATABASE", "kumo_example"),
    Pooling = true,
    MaxPoolSize = 20,
};
var connString = csb.ConnectionString;

app.UseDefaultFiles();   // serve index.html on "/"
app.UseStaticFiles();    // serve wwwroot assets

// --- summary cards ---------------------------------------------------------
app.MapGet("/api/summary", async () =>
{
    await using var conn = new NpgsqlConnection(connString);
    await conn.OpenAsync();

    await using var cmd = new NpgsqlCommand(
        """
        SELECT
            (SELECT count(*)::int FROM users),
            (SELECT count(*)::int FROM orders),
            (SELECT count(*)::int FROM predictions),
            (SELECT count(*)::int FROM predictions WHERE target_pred),
            (SELECT to_char(max(prediction_time), 'YYYY-MM-DD HH24:MI:SS') FROM predictions)
        """, conn);

    await using var r = await cmd.ExecuteReaderAsync();
    await r.ReadAsync();

    return Results.Ok(new
    {
        users = r.GetInt32(0),
        orders = r.GetInt32(1),
        predictions = r.GetInt32(2),
        predictedTrue = r.GetInt32(3),
        anchor = r.IsDBNull(4) ? null : r.GetString(4),
    });
});

// --- ranked predictions ----------------------------------------------------
app.MapGet("/api/predictions", async (int limit = 20, string sort = "desc") =>
{
    limit = Math.Clamp(limit, 1, 500);
    var direction = sort.Equals("asc", StringComparison.OrdinalIgnoreCase) ? "ASC" : "DESC";

    await using var conn = new NpgsqlConnection(connString);
    await conn.OpenAsync();

    await using var cmd = new NpgsqlCommand(
        $"""
        SELECT u.user_id, u.country, u.age, u.is_vip,
               p.target_pred, p.true_prob, p.false_prob, p.prediction_time
        FROM predictions p
        JOIN users u USING (user_id)
        ORDER BY p.true_prob {direction}
        LIMIT {limit}
        """, conn);

    await using var r = await cmd.ExecuteReaderAsync();
    // C# 15 collection-expression argument: pre-size the list to `limit`.
    List<object> rows = [with(limit)];
    while (await r.ReadAsync())
    {
        rows.Add(new
        {
            userId = r.GetInt32(0),
            country = r.GetString(1),
            age = r.GetInt32(2),
            vip = r.GetBoolean(3),
            pred = r.GetBoolean(4),
            trueProb = r.GetDouble(5),
            falseProb = r.GetDouble(6),
            predictionTime = r.GetDateTime(7).ToString("yyyy-MM-dd HH:mm:ss"),
        });
    }

    return Results.Ok(rows);
});

// --- per-country breakdown -------------------------------------------------
app.MapGet("/api/countries", async () =>
{
    await using var conn = new NpgsqlConnection(connString);
    await conn.OpenAsync();

    await using var cmd = new NpgsqlCommand(
        """
        SELECT u.country,
               count(*)::int                              AS total,
               count(*) FILTER (WHERE p.target_pred)::int AS predicted_true,
               avg(p.true_prob) * 100                     AS avg_true_pct
        FROM predictions p
        JOIN users u USING (user_id)
        GROUP BY u.country
        ORDER BY avg_true_pct DESC
        """, conn);

    await using var r = await cmd.ExecuteReaderAsync();
    List<object> rows = [];
    while (await r.ReadAsync())
    {
        rows.Add(new
        {
            country = r.GetString(0),
            total = r.GetInt32(1),
            predictedTrue = r.GetInt32(2),
            avgTruePct = r.GetDouble(3),
        });
    }

    return Results.Ok(rows);
});

app.MapGet("/api/benchmarks", async () =>
{
    await using var conn = new NpgsqlConnection(connString);
    await conn.OpenAsync();

    await using var cmd = new NpgsqlCommand(
        """
        SELECT method, lines_of_code, prep_time_s, train_time_s,
               predict_time_s, auroc, auprc, note
        FROM benchmarks
        ORDER BY method
        """, conn);

    await using var r = await cmd.ExecuteReaderAsync();
    List<object> rows = [];
    while (await r.ReadAsync())
    {
        rows.Add(new
        {
            method = r.GetString(0),
            linesOfCode = r.GetInt32(1),
            prepTimeS = r.GetDouble(2),
            trainTimeS = r.GetDouble(3),
            predictTimeS = r.GetDouble(4),
            auroc = r.IsDBNull(5) ? (double?)null : r.GetDouble(5),
            auprc = r.IsDBNull(6) ? (double?)null : r.GetDouble(6),
            note = r.GetString(7),
        });
    }

    return Results.Ok(rows);
});

app.Run();