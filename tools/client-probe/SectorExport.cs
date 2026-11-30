using AnimeStudio;
using System.Text.Json;
using System.Security.Cryptography;

// Read the actual packed-sector header, including anonymous assets. Never infer
// a world location from archive ordering or import another world's scene by name.
static class SectorExport
{
    public static void Run(string input,string output,int x0,int x1,int z0,int z1)
    {
        if(Directory.Exists(output)) throw new IOException("Evidence directory exists");
        Directory.CreateDirectory(output);
        Logger.Default=new ProbeLogger(Path.Combine(output,"parser.log"));
        Logger.Flags=LoggerEvent.Warning|LoggerEvent.Error;
        var manager=new AssetsManager { Game=GameManager.GetGame("GI"),ResolveDependencies=false,SkipProcess=true };
        manager.LoadFiles([Path.GetFullPath(input)],mergeSplitAssets:false);
        var sectors=new List<object>();
        var rejected=new List<object>();
        int total=0;
        foreach(var file in manager.assetsFileList)
        foreach(var info in file.m_Objects.Where(o=>o.classID==3888879)) {
            total++;
            var reader=new ObjectReader(file.reader,file,info,manager.Game);
            reader.Reset();
            var bytes=reader.ReadBytes(checked((int)info.byteSize));
            try {
                using var raw=new BinaryReader(new MemoryStream(bytes));
                int n=raw.ReadInt32();
                if(n<0 || n>512) throw new InvalidDataException("Sector name size");
                string name=System.Text.Encoding.UTF8.GetString(raw.ReadBytes(n));
                raw.BaseStream.Position=(raw.BaseStream.Position+3)&~3L;
                var streams=new List<object>();
                var cells=new List<int[]>();
                for(int group=0;group<2;group++) {
                  int count=raw.ReadInt32();
                  if(count<0 || count>4096) throw new InvalidDataException("Sector group count");
                  for(int i=0;i<count;i++) {
                    int length=raw.ReadInt32();
                    if(length<=0 || length>bytes.Length-raw.BaseStream.Position-24)
                        throw new InvalidDataException("Packed sector stream size");
                    int offset=checked((int)raw.BaseStream.Position);
                    raw.BaseStream.Position=(raw.BaseStream.Position+length+3)&~3L;
                    int codec=raw.ReadInt32(),decodedLength=raw.ReadInt32();
                    int[] location=[raw.ReadInt32(),raw.ReadInt32(),raw.ReadInt32(),raw.ReadInt32()];
                    if(codec!=8 || decodedLength<=0 || decodedLength>16000000)
                        throw new InvalidDataException("Sector metadata mismatch");
                    if(location[0]>=x0 && location[0]<=x1 && location[2]>=z0 && location[2]<=z1) {
                        cells.Add(location);
                        streams.Add(new {group,cell=location,offset,length,codec,decodedLength});
                    }
                  }
                }
                if(raw.BaseStream.Position!=bytes.Length) throw new InvalidDataException("Trailing sector data");
                // Cell integers are source metadata. The consumer verifies their
                // scale/frame separately; this exporter applies no world transform.
                if(cells.Count==0) continue;
                string path=Path.Combine(file.fileName,info.m_PathID+".raw");
                Directory.CreateDirectory(Path.Combine(output,file.fileName));
                File.WriteAllBytes(Path.Combine(output,path),bytes);
                sectors.Add(new {cab=file.fileName,id=info.m_PathID,name,cells,streams,path,
                    sha256=Convert.ToHexString(SHA256.HashData(bytes))});
            } catch(Exception e) when(e is IOException or InvalidDataException or ArgumentException) {
                rejected.Add(new {cab=file.fileName,id=info.m_PathID,error=e.Message});
            }
        }
        using var source=File.OpenRead(input);
        File.WriteAllText(Path.Combine(output,"sectors.json"),JsonSerializer.Serialize(new {
            input=Path.GetFullPath(input),sha256=Convert.ToHexString(SHA256.HashData(source)),total,sectors,rejected
        },new JsonSerializerOptions {WriteIndented=true}));
        manager.Clear();
        Console.WriteLine($"Sectors: inspected={total}, selected={sectors.Count}, rejected={rejected.Count}");
    }
}
