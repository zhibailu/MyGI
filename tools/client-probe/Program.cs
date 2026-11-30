// Offline resource probe. No game process, input, memory or installation writes.
using AnimeStudio;
using System.Text.Json;
using System.Diagnostics;
using System.Text.RegularExpressions;

if (args.Length == 3 && args[0] == "--animation-motion") {
    AnimationMotionExport.Run(args[1], args[2]);
    return;
}

if (args.Length == 3 && args[0] == "--motion-data") {
    MotionDataExport.Run(args[1], args[2]);
    return;
}

if(args.Length==3 && args[0]=="--bundle-index") {
    BundleIndex.Run(args[1],args[2]);
    return;
}

if(args.Length==3 && (args[0]=="--asset-index" || args[0]=="--legacy-refs")) {
    AssetIndex.Run(args[1],args[2],args[0]=="--legacy-refs");
    return;
}

if (args.Length == 7 && args[0] == "--sectors") {
    SectorExport.Run(args[1],args[2],int.Parse(args[3]),int.Parse(args[4]),int.Parse(args[5]),int.Parse(args[6]));
    return;
}

bool displayDetails = args.Length > 0 && args[0] == "--display";
if (displayDetails) args = args.Skip(1).ToArray();
bool terrainCollisionOnly = args.Length == 3 && args[0] == "--terrain-collision";
bool worldRenderOnly = args.Length == 3 && args[0] == "--world-render";
bool areaRenderOnly = args.Length == 3 && args[0] == "--area-render";
bool renderVariantsOnly = args.Length == 3 && args[0] == "--render-variants";
bool waterTilesOnly = args.Length == 3 && args[0] == "--water-tiles";
if (terrainCollisionOnly || worldRenderOnly || areaRenderOnly || renderVariantsOnly || waterTilesOnly) args = args.Skip(1).ToArray();
string? selectedCab = null;
int? selectedClass = null;
if (args.Length == 4 && args[0] is "--cab" or "--cabs" or "--cabs-file")
{
    selectedCab = args[0] == "--cabs-file"
        ? string.Join(',', JsonSerializer.Deserialize<string[]>(File.ReadAllText(args[1]))
            ?? throw new InvalidDataException("Missing CAB selection array"))
        : args[1];
    args = args.Skip(2).ToArray();
}
if (args.Length == 4 && args[0] == "--class")
{
    selectedClass = int.Parse(args[1]);
    args = args.Skip(2).ToArray();
}

if (args.Length == 3 && args[0] == "--terrain")
{
    TerrainExport.Run(args[1], args[2]);
    return;
}

if (args.Length >= 1 && args[0] == "--catalog")
{
    Catalog.Run(args[1], args[2], int.Parse(args[3]));
    return;
}

if (args.Length < 2) throw new ArgumentException("ClientProbe <copied .blk> <new output directory>");
var input = Path.GetFullPath(args[0]);
var output = Path.GetFullPath(args[1]);
if (Directory.Exists(output)) throw new IOException("Refusing to overwrite probe evidence");
Directory.CreateDirectory(output);
Logger.Default = new ProbeLogger(Path.Combine(output, "parser.log"));
Logger.Flags = LoggerEvent.Info | LoggerEvent.Warning | LoggerEvent.Error;
foreach (ClassIDType type in Enum.GetValues<ClassIDType>()) TypeFlags.SetType(type, false, false);
foreach (var name in new[] { "GameObject", "Transform", "Mesh", "MeshFilter", "MeshRenderer", "Material", "IndexObject", "AssetBundle", "TextAsset", "MiHoYoBinData", "MonoBehaviour", "MonoScript" })
    TypeFlags.SetType(Enum.Parse<ClassIDType>(name), true, false);
if (displayDetails) TypeFlags.SetType(ClassIDType.Texture2D, true, false);
var manager = new AssetsManager { Game = GameManager.GetGame("GI"), ResolveDependencies = false };
var watch = Stopwatch.StartNew();
manager.LoadFiles(new[] { input }, mergeSplitAssets: false);
var options = new JsonSerializerOptions { WriteIndented = true, IncludeFields = true };
var selected = manager.assetsFileList.AsEnumerable();
if (selectedCab != null)
{
    var requestedCabs=selectedCab.Split(',').ToHashSet(StringComparer.OrdinalIgnoreCase);
    selected = selected.Where(f => requestedCabs.Contains(f.fileName));
}
if (selectedClass != null)
{
    selected = selected.Where(f => f.m_Objects.Any(o => o.classID == selectedClass.Value));
}
if (terrainCollisionOnly || worldRenderOnly || areaRenderOnly || renderVariantsOnly || waterTilesOnly)
{
    var pattern = waterTilesOnly ? @"^BigWorld_-?\d+_-?\d+_WaterTile_\d+$"
        : terrainCollisionOnly ? @"^BigWorld_-?\d+_-?\d+_TerrainMesh_.*_Col$"
        : renderVariantsOnly ? @"^(?:Stages_)?(?:BigWorld_-?\d+_-?\d+|Area_.+|Tunnel_.+)(?:_.+)?_HLOD_Lod0$"
        : areaRenderOnly ? @"^(?:Stages_)?(?:Area|Tunnel)_.*_Constant_HLOD_Lod0$"
        : @"^(?:Stages_)?BigWorld_-?\d+_-?\d+_Constant_HLOD_Lod0$";
    var names = manager.assetsFileList.SelectMany(f => f.Objects).Where(o => o is GameObject or Mesh)
        .Select(o => o.Name).Where(n => Regex.IsMatch(n,pattern)
            && (!renderVariantsOnly || !n.EndsWith("_Constant_HLOD_Lod0",StringComparison.Ordinal)))
        .ToHashSet();
    selected = selected.Where(f => f.Objects.Any(o =>
        (o is GameObject || o is Mesh) && names.Contains(o.Name)));
}
var selectedFiles = selected.ToArray();
var files = selectedFiles.Select(f => new {
    f.fileName, f.unityVersion,
    types = f.m_Types.Select(t => new { t.classID, tree = t.m_Type?.m_Nodes.Count }),
    objects = f.Objects.Select(o => new { id = o.m_PathID, type = o.type.ToString(), name = o.Name, bytes = o.byteSize }),
    counts = f.m_Objects.GroupBy(o => o.classID).ToDictionary(g => g.Key.ToString(), g => g.Count()),
    externals = f.m_Externals.Select(e => e.pathName)
}).ToArray();
File.WriteAllText(Path.Combine(output, "index.json"), JsonSerializer.Serialize(new { input, milliseconds = watch.Elapsed.TotalMilliseconds, files }, options));
foreach (var file in selectedFiles)
{
    // Preserve complete serialized CABs for types without a maintained decoder,
    // rather than pretending their generic Object wrapper is parsed geometry.
    if (file.m_Objects.Any(o => o.classID is 156 or 238 or 3888879 or 64 or 65 or 114 or 1208 || o.classID == selectedClass))
    {
        file.reader.Position = 0;
        using var cab = File.Create(Path.Combine(output, file.fileName + ".assets"));
        file.reader.BaseStream.CopyTo(cab);
    }
    var directory = Path.Combine(output, file.fileName);
    Directory.CreateDirectory(directory);
    foreach (var obj in file.Objects)
    {
        var stem = Path.Combine(directory, obj.m_PathID.ToString());
        switch (obj)
        {
            case MonoBehaviour behaviour:
                File.WriteAllText(stem + ".behaviour.json", JsonSerializer.Serialize(new {
                    id=obj.m_PathID, name=behaviour.Name,
                    gameObject=new { behaviour.m_GameObject.m_FileID,behaviour.m_GameObject.m_PathID },
                    script=new { behaviour.m_Script.m_FileID,behaviour.m_Script.m_PathID }
                }, options));
                break;
            case MonoScript script:
                File.WriteAllText(stem + ".script.json", JsonSerializer.Serialize(new {
                    id=obj.m_PathID,script.m_ClassName,script.m_Namespace,script.m_AssemblyName
                }, options));
                break;
            case GameObject go:
                File.WriteAllText(stem + ".gameobject.json", JsonSerializer.Serialize(new {
                    id = obj.m_PathID, name = go.Name,
                    components = go.m_Components.Select(p => new { p.m_FileID, p.m_PathID })
                }, options));
                break;
            case AssetBundle bundle:
                File.WriteAllText(stem + ".bundle.json", JsonSerializer.Serialize(bundle.m_Container.Select(x => new {
                    name=x.Key, x.Value.preloadIndex,x.Value.preloadSize,
                    x.Value.asset.m_FileID,x.Value.asset.m_PathID
                }), options));
                break;
            case Mesh mesh when mesh.m_Vertices != null && mesh.m_Indices.Count > 0:
                File.WriteAllText(stem + ".submeshes.json", JsonSerializer.Serialize(
                    mesh.m_SubMeshes.Select(s => new { s.indexCount, s.topology, s.baseVertex }), options));
                using (var writer = new BinaryWriter(File.Create(stem + ".meshbin")))
                {
                    writer.Write(mesh.m_VertexCount);
                    writer.Write(mesh.m_Vertices.Length);
                    writer.Write(mesh.m_Indices.Count);
                    foreach (var value in mesh.m_Vertices) writer.Write(value);
                    foreach (var value in mesh.m_Indices) writer.Write(value);
                }
                if (displayDetails && mesh.m_UV0 != null)
                    File.WriteAllText(stem + ".uv0.json", JsonSerializer.Serialize(mesh.m_UV0, options));
                break;
            case MeshRenderer renderer:
                File.WriteAllText(stem + ".renderer.json", JsonSerializer.Serialize(new {
                    id = obj.m_PathID,
                    gameObject = new { renderer.m_GameObject.m_FileID, renderer.m_GameObject.m_PathID },
                    materials = renderer.m_Materials.Select(p => new { p.m_FileID, p.m_PathID })
                }, options));
                break;
            case Material material:
                File.WriteAllText(stem + ".material.json", JsonSerializer.Serialize(new {
                    id = obj.m_PathID, name = material.Name,
                    shader = new { material.m_Shader.m_FileID, material.m_Shader.m_PathID },
                    floats = material.m_SavedProperties.m_Floats,
                    colors = material.m_SavedProperties.m_Colors,
                    textures = material.m_SavedProperties.m_TexEnvs.Select(pair => new {
                        name = pair.Key,
                        texture = new { pair.Value.m_Texture.m_FileID, pair.Value.m_Texture.m_PathID },
                        scale = pair.Value.m_Scale, offset = pair.Value.m_Offset
                    })
                }, options));
                break;
            case Texture2D texture:
                File.WriteAllText(stem + ".texture.json", JsonSerializer.Serialize(new {
                    id = obj.m_PathID, name = texture.Name, width = texture.m_Width,
                    height = texture.m_Height, format = texture.m_TextureFormat.ToString()
                }, options));
                using (var bitmap = texture.ConvertToImage(true))
                {
                    if (bitmap != null)
                    {
                        using var encoded = bitmap.Encode(SkiaSharp.SKEncodedImageFormat.Png, 100);
                        using var destination = File.Create(stem + ".png");
                        encoded.SaveTo(destination);
                    }
                }
                break;
            case Transform transform:
                File.WriteAllText(stem + ".transform.json", JsonSerializer.Serialize(new {
                    id = obj.m_PathID, transform.m_LocalPosition, transform.m_LocalRotation, transform.m_LocalScale,
                    parent = new { transform.m_Father.m_FileID, transform.m_Father.m_PathID },
                    gameObject = new { transform.m_GameObject.m_FileID, transform.m_GameObject.m_PathID }
                }, options));
                break;
            case IndexObject index:
                File.WriteAllText(stem + ".index.json", JsonSerializer.Serialize(index.AssetMap.Select(x => new {
                    name = x.Key, x.Value.Size, x.Value.Object.m_FileID, x.Value.Object.m_PathID
                }), options));
                break;
            case TextAsset text:
                File.WriteAllBytes(stem + ".text", text.m_Script);
                break;
            case MeshFilter filter:
                File.WriteAllText(stem + ".filter.json", JsonSerializer.Serialize(new {
                    id = obj.m_PathID,
                    gameObject = new { filter.m_GameObject.m_FileID, filter.m_GameObject.m_PathID },
                    mesh = new { filter.m_Mesh.m_FileID, filter.m_Mesh.m_PathID }
                }, options));
                break;
            case MiHoYoBinData bin:
                File.WriteAllBytes(stem + ".bindata", bin.RawData);
                break;
        }
        if ((int)obj.type is 1 or 23 or 156 or 64 or 65 or 135 or 136 or 114 or 3888879 or 1202048452 || (int)obj.type == selectedClass)
            File.WriteAllBytes(stem + ".raw", obj.GetRawData());
    }
}
Console.WriteLine($"Parsed {files.Length} serialized files, {manager.assetsFileList.Sum(f => f.m_Objects.Count)} objects in {watch.Elapsed.TotalSeconds:F2}s");
manager.Clear();
if (files.Length == 0) Environment.ExitCode = 2;

sealed class ProbeLogger(string path) : ILogger
{
    public void Log(LoggerEvent level, string message) => File.AppendAllText(path, $"[{level}] {message}\n");
}
