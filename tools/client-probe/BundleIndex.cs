using AnimeStudio;
using System.Security.Cryptography;
using System.Text.Json;

static class BundleIndex
{
    // Resource hashes are container names, not Unity object PathIDs. Preserve
    // their actual target PPtrs and CAB identity without resolving dependencies.
    public static void Run(string catalog, string output)
    {
        if (Directory.Exists(output)) throw new IOException("Evidence directory exists");
        Directory.CreateDirectory(output);
        Logger.Default = new ProbeLogger(Path.Combine(output,"parser.log"));
        Logger.Flags = LoggerEvent.Warning | LoggerEvent.Error;
        var manager = new AssetsManager { Game=GameManager.GetGame("GI"),
            ResolveDependencies=false, SkipProcess=true };
        var scratch=Path.Combine(output,"scratch.blk");
        using var writer=new StreamWriter(Path.Combine(output,"bundles.jsonl"));
        int index=0;
        try {
            foreach(var line in File.ReadLines(catalog)) {
                if(File.Exists(Path.Combine(output,"STOP"))) break;
                using var row=JsonDocument.Parse(line);
                var source=row.RootElement.GetProperty("source").GetString()!;
                var expected=row.RootElement.GetProperty("sha256").GetString()!;
                File.Copy(source,scratch,true);
                string digest;
                using(var stream=File.OpenRead(scratch))
                    digest=Convert.ToHexString(SHA256.HashData(stream));
                if(!string.Equals(digest,expected,StringComparison.OrdinalIgnoreCase))
                    throw new IOException("Client changed since catalog: "+source);
                manager.LoadFiles(new[]{Path.GetFullPath(scratch)},mergeSplitAssets:false);
                var bundles=new List<object>();
                foreach(var file in manager.assetsFileList)
                foreach(var info in file.m_Objects) {
                    if(info.classID!=142) continue;
                    var b=new AssetBundle(new ObjectReader(file.reader,file,info,manager.Game));
                    bundles.Add(new {cab=file.fileName,id=info.m_PathID,name=b.Name,
                        externals=file.m_Externals.Select(e=>e.pathName).ToArray(),
                        containers=b.m_Container.Select(e=>new {name=e.Key,
                            file=e.Value.asset.m_FileID,path=e.Value.asset.m_PathID}).ToArray()});
                }
                writer.WriteLine(JsonSerializer.Serialize(new {source,sha256=digest,bundles}));
                writer.Flush();
                manager.Clear();
                Console.WriteLine($"{++index}: {Path.GetFileName(source)} bundles={bundles.Count}");
            }
        } finally {manager.Clear(); if(File.Exists(scratch)) File.Delete(scratch);}
    }
}
