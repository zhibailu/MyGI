using AnimeStudio;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;

static class Catalog
{
    // Copy each selected block before parsing. One scratch file bounds disk usage.
    public static void Run(string source, string output, int count)
    {
        if (Directory.Exists(output)) throw new IOException("Evidence directory exists");
        Directory.CreateDirectory(output);
        Logger.Default = new ProbeLogger(Path.Combine(output, "parser.log"));
        Logger.Flags = LoggerEvent.Warning | LoggerEvent.Error;
        var paths = Directory.GetFiles(source, "*.blk", SearchOption.AllDirectories).Order().ToArray();
        var chosen = count >= paths.Length ? paths : Enumerable.Range(0, count).Select(i => paths[(int)((long)i * paths.Length / count)]).ToArray();
        using var writer = new StreamWriter(Path.Combine(output, "catalog.jsonl"));
        var manager = new AssetsManager { Game = GameManager.GetGame("GI"), ResolveDependencies = false, SkipProcess = true };
        var scratch = Path.Combine(output, "scratch.blk");
        for (int index = 0; index < chosen.Length; index++)
        {
            if (File.Exists(Path.Combine(output, "STOP"))) break;
            var path = chosen[index];
            var watch = Stopwatch.StartNew();
            File.Copy(path, scratch, true);
            using var stream = File.OpenRead(scratch);
            var hash = Convert.ToHexString(SHA256.HashData(stream));
            stream.Close();
            manager.LoadFiles(new[] { scratch }, mergeSplitAssets: false);
            var entries = new List<object>();
            foreach (var file in manager.assetsFileList)
            foreach (var info in file.m_Objects)
            {
                if (info.classID is not (1 or 43 or 49 or 156 or 238 or 3888879 or 1210)) continue;
                var reader = new ObjectReader(file.reader, file, info, manager.Game);
                string name = "";
                try { name = info.classID == 1 ? new GameObject(reader).Name : new ProbeName(reader).Name; }
                catch (Exception e) { name = "PARSE_ERROR:" + e.GetType().Name; }
                entries.Add(new { cab = file.fileName, id = info.m_PathID, type = info.classID, name, bytes = info.byteSize });
            }
            var counts = manager.assetsFileList.SelectMany(f => f.m_Objects).GroupBy(o => o.classID).ToDictionary(g => g.Key.ToString(), g => g.Count());
            writer.WriteLine(JsonSerializer.Serialize(new { source = path, sha256 = hash, bytes = new FileInfo(scratch).Length, files = manager.assetsFileList.Count, counts, entries, milliseconds = watch.Elapsed.TotalMilliseconds }));
            writer.Flush();
            Console.WriteLine($"{index + 1}/{chosen.Length}: {Path.GetFileName(path)} files={manager.assetsFileList.Count} meshes={counts.GetValueOrDefault("43")} sectors={counts.GetValueOrDefault("3888879")}");
            manager.Clear();
        }
        File.Delete(scratch);
    }
}

sealed class ProbeName(ObjectReader reader) : NamedObject(reader);
