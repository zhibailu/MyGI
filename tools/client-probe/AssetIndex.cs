using AnimeStudio;
using System.Security.Cryptography;
using System.Text.Json;

static class AssetIndex
{
    // Metadata only. The caller supplies a hash-verified resource copy.
    public static void Run(string input, string output, bool legacyRaw=false)
    {
        if (Directory.Exists(output)) throw new IOException("Evidence directory exists");
        Directory.CreateDirectory(output);
        Logger.Default = new ProbeLogger(Path.Combine(output,"parser.log"));
        Logger.Flags = LoggerEvent.Warning | LoggerEvent.Error;
        var manager = new AssetsManager { Game=GameManager.GetGame("GI"),
            ResolveDependencies=false, SkipProcess=true };
        using var source = File.OpenRead(input);
        var sha256=Convert.ToHexString(SHA256.HashData(source));
        source.Close();
        try {
            manager.LoadFiles(new[]{Path.GetFullPath(input)},mergeSplitAssets:false);
            using var writer=new StreamWriter(Path.Combine(output,"assets.jsonl"));
            int count=0;
            foreach(var file in manager.assetsFileList) {
                var entries=new List<object>();
                var scripts=new Dictionary<long,string>();
                var behaviours=new List<MonoBehaviour>();
                foreach(var info in file.m_Objects) {
                    if(info.classID is not (114 or 115 or 1210)) continue;
                    var reader=new ObjectReader(file.reader,file,info,manager.Game);
                    if(info.classID==1210) {
                        var index=new IndexObject(reader);
                        foreach(var pair in index.AssetMap)
                            entries.Add(new {kind="asset",id=info.m_PathID,name=pair.Key,
                                file=pair.Value.Object.m_FileID,path=pair.Value.Object.m_PathID,
                                bytes=pair.Value.Size});
                    } else if(info.classID==114) {
                        var b=new MonoBehaviour(reader);
                        if(legacyRaw) behaviours.Add(b);
                        entries.Add(new {kind="behaviour",id=info.m_PathID,name=b.Name,
                            scriptFile=b.m_Script.m_FileID,scriptPath=b.m_Script.m_PathID,
                            bytes=info.byteSize});
                    } else {
                        var s=new MonoScript(reader);
                        scripts[info.m_PathID]=s.m_ClassName;
                        entries.Add(new {kind="script",id=info.m_PathID,name=s.m_ClassName,
                            ns=s.m_Namespace,assembly=s.m_AssemblyName});
                    }
                }
                foreach(var b in behaviours) {
                    if(b.m_Script.m_FileID!=0 || !scripts.TryGetValue(b.m_Script.m_PathID,out var name) ||
                       name is not ("SECTR_FinMap" or "SectorMonoAssetData")) continue;
                    var directory=Path.Combine(output,file.fileName);
                    Directory.CreateDirectory(directory);
                    File.WriteAllBytes(Path.Combine(directory,b.m_PathID+".raw"),b.GetRawData());
                }
                if(entries.Count==0) continue;
                writer.WriteLine(JsonSerializer.Serialize(new {cab=file.fileName,
                    externals=file.m_Externals.Select(e=>e.pathName),entries}));
                count+=entries.Count;
            }
            File.WriteAllText(Path.Combine(output,"source.json"),JsonSerializer.Serialize(new {
                input=Path.GetFullPath(input),sha256,entries=count}));
            Console.WriteLine($"Indexed {count} metadata entries");
        } finally {manager.Clear();}
    }
}
