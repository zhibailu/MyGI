using AnimeStudio;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

// Offline evidence archive: original payload bytes, identities and search hits.
// Keyword matches are leads, never interpreted movement parameters.
static class MotionDataExport
{
    static readonly Regex Interesting = new(
        @"stamina|locomotion|climb|glid|swim|gravity|fallvelocity|fallheight|jumpspeed|movespeed|movevelocity|capsule|stepoffset|slopelimit|interaction|interactdistance|pickuprange|worldposition|localposition|grounded",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);
    static readonly Regex Printable = new(@"[\x20-\x7e]{5,}", RegexOptions.Compiled);

    public static void Run(string input, string output)
    {
        input = Path.GetFullPath(input);
        output = Path.GetFullPath(output);
        if (Directory.Exists(output)) throw new IOException("Evidence directory exists");
        Directory.CreateDirectory(output);
        Logger.Default = new ProbeLogger(Path.Combine(output, "parser.log"));
        Logger.Flags = LoggerEvent.Warning | LoggerEvent.Error;
        var watch = Stopwatch.StartNew();
        string sourceHash;
        using (var source = File.OpenRead(input))
            sourceHash = Convert.ToHexString(SHA256.HashData(source));
        var manager = new AssetsManager {
            Game = GameManager.GetGame("GI"), ResolveDependencies = false, SkipProcess = true
        };
        var kinds = new Dictionary<int, int>();
        var files = new List<object>();
        int matched = 0, exported = 0, jsonPayloads = 0;
        try {
            manager.LoadFiles(new[] { input }, mergeSplitAssets: false);
            using var payload = File.Create(Path.Combine(output, "payloads.bin"));
            using var indexWriter = new StreamWriter(Path.Combine(output, "payloads.jsonl"), false, new UTF8Encoding(false));
            using var matchesWriter = new StreamWriter(Path.Combine(output, "matches.jsonl"), false, new UTF8Encoding(false));
            using var scriptWriter = new StreamWriter(Path.Combine(output, "scripts.jsonl"), false, new UTF8Encoding(false));
            foreach (var file in manager.assetsFileList) {
                var aliases = new Dictionary<(int file, long path), List<string>>();
                foreach (var info in file.m_Objects.Where(o => o.classID == 1210)) {
                    var entry = new IndexObject(new ObjectReader(file.reader, file, info, manager.Game));
                    foreach (var pair in entry.AssetMap) {
                        var key = (pair.Value.Object.m_FileID, pair.Value.Object.m_PathID);
                        if (!aliases.TryGetValue(key, out var names)) aliases[key] = names = new();
                        names.Add(pair.Key);
                    }
                }
                files.Add(new {
                    file.fileName, file.unityVersion,
                    types = file.m_Types.Select(t => new { t.classID, treeNodes = t.m_Type?.m_Nodes.Count }),
                    counts = file.m_Objects.GroupBy(o => o.classID).ToDictionary(g => g.Key.ToString(), g => g.Count()),
                    externals = file.m_Externals.Select(e => e.pathName)
                });
                foreach (var info in file.m_Objects) {
                    kinds[info.classID] = kinds.GetValueOrDefault(info.classID) + 1;
                    if (info.classID is not (49 or 1208 or 114 or 115 or 135 or 136 or 143)) continue;
                    var reader = new ObjectReader(file.reader, file, info, manager.Game);
                    if (info.classID == 115) {
                        var script = new MonoScript(reader);
                        scriptWriter.WriteLine(JsonSerializer.Serialize(new {
                            cab = file.fileName, id = info.m_PathID, script.m_ClassName,
                            script.m_Namespace, script.m_AssemblyName
                        }));
                        continue;
                    }
                    byte[] data;
                    string? name = null;
                    object? scriptReference = null;
                    if (info.classID == 1208) data = new MiHoYoBinData(reader).RawData;
                    else if (info.classID == 49) {
                        var text = new TextAsset(reader);
                        data = text.m_Script; name = text.Name;
                    } else if (info.classID == 114) {
                        var behaviour = new MonoBehaviour(reader);
                        name = behaviour.Name;
                        scriptReference = new { behaviour.m_Script.m_FileID, behaviour.m_Script.m_PathID };
                        data = behaviour.GetRawData();
                    } else data = new AnimeStudio.Object(reader).GetRawData();
                    long offset = payload.Position;
                    payload.Write(data);
                    bool isJson = false;
                    if (data.Length > 1 && (data[0] == '{' || data[0] == '[')) {
                        try { using var doc = JsonDocument.Parse(data); isJson = true; }
                        catch (JsonException) { }
                    }
                    if (isJson) jsonPayloads++;
                    var searchable = Encoding.Latin1.GetString(data);
                    var hits = Printable.Matches(searchable).Cast<Match>()
                        .Where(m => Interesting.IsMatch(m.Value))
                        .Take(24).Select(m => new {
                            offset = m.Index, text = m.Value.Length > 500 ? m.Value[..500] : m.Value
                        }).ToArray();
                    aliases.TryGetValue((0, info.m_PathID), out var objectAliases);
                    var record = new {
                        cab = file.fileName, id = info.m_PathID, type = info.classID,
                        name, aliases = objectAliases, offset, bytes = data.Length, isJson,
                        sha256 = Convert.ToHexString(SHA256.HashData(data)), scriptReference
                    };
                    indexWriter.WriteLine(JsonSerializer.Serialize(record));
                    exported++;
                    if (hits.Length > 0 || Interesting.IsMatch(name ?? "")) {
                        matchesWriter.WriteLine(JsonSerializer.Serialize(new { asset = record, hits }));
                        matched++;
                    }
                }
            }
            payload.Flush(); indexWriter.Flush(); matchesWriter.Flush(); scriptWriter.Flush();
            var summary = new {
                source = input, sha256 = sourceHash, elapsedSeconds = watch.Elapsed.TotalSeconds,
                sourceBytes = new FileInfo(input).Length, payloadBytes = payload.Length,
                exported, jsonPayloads, matched, counts = kinds, files,
                interpretation = "Raw offline payloads; names and keyword matches do not establish field semantics."
            };
            File.WriteAllText(Path.Combine(output, "summary.json"), JsonSerializer.Serialize(summary));
            Console.WriteLine(JsonSerializer.Serialize(new {
                exported, jsonPayloads, matched, payloadBytes = payload.Length,
                elapsedSeconds = watch.Elapsed.TotalSeconds
            }));
        } finally { manager.Clear(); }
    }
}
