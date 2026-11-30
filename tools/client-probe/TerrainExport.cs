using AnimeStudio;
using System.Security.Cryptography;
using System.Text.Json;

// Extract only TerrainData objects, avoiding unrelated meshes/textures and CABs.
static class TerrainExport
{
    public static void Run(string input, string output)
    {
        if (Directory.Exists(output)) throw new IOException("Evidence directory exists");
        Directory.CreateDirectory(output);
        Logger.Default = new ProbeLogger(Path.Combine(output,"parser.log"));
        Logger.Flags = LoggerEvent.Warning | LoggerEvent.Error;
        var manager = new AssetsManager { Game = GameManager.GetGame("GI"), ResolveDependencies = false, SkipProcess = true };
        manager.LoadFiles(new[] { Path.GetFullPath(input) }, mergeSplitAssets:false);
        var files = new List<object>();
        foreach (var file in manager.assetsFileList)
        {
            var objects = new List<object>();
            foreach (var info in file.m_Objects.Where(o => o.classID == 156))
            {
                var reader = new ObjectReader(file.reader,file,info,manager.Game);
                var named = new ProbeName(reader);
                reader.Reset();
                var bytes = reader.ReadBytes(checked((int)info.byteSize));
                if (bytes.Length != info.byteSize) throw new EndOfStreamException();
                var directory = Path.Combine(output,file.fileName);
                Directory.CreateDirectory(directory);
                File.WriteAllBytes(Path.Combine(directory,info.m_PathID+".raw"),bytes);
                objects.Add(new { id=info.m_PathID,type="TerrainData",name=named.Name,bytes=bytes.Length });
            }
            if (objects.Count>0) files.Add(new { fileName=file.fileName, file.unityVersion, objects });
        }
        using var source = File.OpenRead(input);
        File.WriteAllText(Path.Combine(output,"index.json"),JsonSerializer.Serialize(new {
            input=Path.GetFullPath(input),sha256=Convert.ToHexString(SHA256.HashData(source)),files
        },new JsonSerializerOptions { WriteIndented=true }));
        manager.Clear();
        if(files.Count==0) throw new InvalidDataException("No TerrainData exported");
        Console.WriteLine($"Exported {files.Count} terrain CABs");
    }
}
