using AnimeStudio;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

// Extract actual clip motion; metadata phase positions are not world speed.
// Read-only client input, one loaded block at a time, no dependency expansion.
static class AnimationMotionExport
{
    public static void Run(string catalog, string output)
    {
        if (Directory.Exists(output)) throw new IOException("Evidence directory exists");
        Directory.CreateDirectory(output);
        Logger.Default = new ProbeLogger(Path.Combine(output, "parser.log"));
        Logger.Flags = LoggerEvent.Warning | LoggerEvent.Error;
        var manager = new AssetsManager {
            Game = GameManager.GetGame("GI"), ResolveDependencies = false, SkipProcess = true
        };
        var selected = new Regex(@"Fly|Climb",
            RegexOptions.IgnoreCase);
        using var writer = new StreamWriter(Path.Combine(output, "clips.jsonl"), false, new UTF8Encoding(false));
        using var sources = new StreamWriter(Path.Combine(output, "sources.jsonl"), false, new UTF8Encoding(false));
        using var controllers = new StreamWriter(Path.Combine(output, "controllers.jsonl"), false, new UTF8Encoding(false));
        var options = new JsonSerializerOptions { IncludeFields = true,
            NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals };
        try {
            foreach (var line in File.ReadLines(catalog)) {
                if (File.Exists(Path.Combine(output, "STOP"))) break;
                using var document = JsonDocument.Parse(line);
                string source = document.RootElement.GetProperty("source").GetString()!;
                string expected = document.RootElement.GetProperty("sha256").GetString()!;
                string digest;
                using (var stream = File.OpenRead(source)) digest = Convert.ToHexString(SHA256.HashData(stream));
                if (!string.Equals(digest, expected, StringComparison.OrdinalIgnoreCase))
                    throw new IOException("Client changed since catalog: " + source);
                int clips = 0, matched = 0;
                try {
                    manager.LoadFiles(new[] { source }, mergeSplitAssets: false);
                    foreach (var file in manager.assetsFileList)
                    foreach (var info in file.m_Objects) {
                        if (info.classID == 91) {
                            var control = new AnimatorController(new ObjectReader(file.reader, file, info, manager.Game));
                            controllers.WriteLine(JsonSerializer.Serialize(new {source, cab=file.fileName,
                                id=info.m_PathID, name=control.Name, names=control.m_TOS,
                                graph=control.m_Controller,
                                clips=control.m_AnimationClips.Select(c => new {c.m_FileID,c.m_PathID}),
                                externals=file.m_Externals.Select(e => e.pathName)},options));
                        }
                        if (info.classID == 221) {
                            var control = new AnimatorOverrideController(new ObjectReader(file.reader, file, info, manager.Game));
                            controllers.WriteLine(JsonSerializer.Serialize(new {source, cab = file.fileName,
                                id = info.m_PathID, name = control.Name,
                                controller = new {control.m_Controller.m_FileID, control.m_Controller.m_PathID},
                                externals = file.m_Externals.Select(e => e.pathName),
                                clips = control.m_Clips.Select(c => new {
                                    original = new {c.m_OriginalClip.m_FileID, c.m_OriginalClip.m_PathID},
                                    replacement = new {c.m_OverrideClip.m_FileID, c.m_OverrideClip.m_PathID}
                                })}));
                        }
                        if (info.classID != 74) continue;
                        clips++;
                        var reader = new ObjectReader(file.reader, file, info, manager.Game);
                        string name = new ProbeName(reader).Name;
                        if (!selected.IsMatch(name)) continue;
                        matched++;
                        try {
                            reader = new ObjectReader(file.reader, file, info, manager.Game);
                            var clip = new AnimationClip(reader);
                            var motion = clip.m_MuscleClip;
                            if (name is "Ani_Avatar_Girl_FlyNormal" or "Ani_Avatar_Girl_ClimbU") {
                                if (motion.m_Clip.m_ACLClip is GIACLClip acl) {
                                    File.WriteAllBytes(Path.Combine(output,name+".acl"),acl.m_ClipData);
                                    File.WriteAllBytes(Path.Combine(output,name+".database"),acl.m_DatabaseData);
                                    File.WriteAllText(Path.Combine(output,name+".bindings.json"),
                                        JsonSerializer.Serialize(clip.m_ClipBindingConstant,options));
                                }
                            }
                            writer.WriteLine(JsonSerializer.Serialize(new {
                                source, sha256 = digest, cab = file.fileName, id = info.m_PathID, name,
                                duration = motion.m_StopTime - motion.m_StartTime,
                                events = clip.m_Events.Select(e => new {
                                    e.time, e.functionName, e.data, e.floatParameter, e.intParameter }),
                                averageSpeed = motion.m_AverageSpeed,
                                deltaPose = motion.m_DeltaPose,
                                start = motion.m_StartX, stop = motion.m_StopX,
                                motionStart=motion.m_MotionStartX, motionStop=motion.m_MotionStopX,
                                muscle=motion.m_Clip,
                                floatCurves = clip.m_FloatCurves.Select(c => new {
                                    c.path, c.attribute, keys = c.curve.m_Curve.Select(k => new {k.time, k.value}) }),
                                positionCurves = clip.m_PositionCurves.Select(c => new {
                                    c.path, keys = c.curve.m_Curve.Select(k => new {k.time, k.value}) }),
                                motion.m_KeepOriginalPositionXZ, motion.m_KeepOriginalPositionY,
                                interpretation = "Clip root motion only; runtime animation blend and speed multipliers require consumer verification."
                            }, options));
                        } catch (Exception error) {
                            writer.WriteLine(JsonSerializer.Serialize(new { source, cab = file.fileName,
                                id = info.m_PathID, name, error = error.Message }));
                        }
                    }
                    sources.WriteLine(JsonSerializer.Serialize(new { source, sha256 = digest, clips, matched }));
                    writer.Flush(); sources.Flush(); controllers.Flush();
                    Console.WriteLine($"{Path.GetFileName(source)}: clips={clips} matched={matched}");
                } finally { manager.Clear(); }
            }
        } finally { manager.Clear(); }
    }
}
