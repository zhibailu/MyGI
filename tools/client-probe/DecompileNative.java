// Offline Ghidra helper: assign recovered symbols, then export selected function bodies.
// Arguments: symbols.tsv output-directory RVA...
// @category MyGI
import ghidra.app.script.GhidraScript;
import ghidra.app.decompiler.DecompInterface;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Function;
import ghidra.program.model.symbol.SourceType;
import ghidra.program.model.data.FloatDataType;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class DecompileNative extends GhidraScript {
    public void run() throws Exception {
        String[] args = getScriptArgs();
        for (String line : Files.readAllLines(Path.of(args[0]), StandardCharsets.UTF_8)) {
            String[] fields = line.split("\t");
            Address address = currentProgram.getImageBase().add(Long.parseLong(fields[0], 16));
            disassemble(address);
            Function function = getFunctionAt(address);
            String name = fields[1].replaceAll("[^A-Za-z0-9_]", "_");
            if (function == null) function = createFunction(address, name);
            else function.setName(name, SourceType.USER_DEFINED);
            // Optional ABI facts, supplied only after checking the native instructions.
            if (function != null && fields.length > 2) {
                if (fields[2].equals("noreturn")) function.setNoReturn(true);
                else if (fields[2].equals("float"))
                    function.setReturnType(FloatDataType.dataType, SourceType.USER_DEFINED);
                else throw new IllegalArgumentException("Unknown ABI annotation: " + fields[2]);
            }
        }
        Path output = Path.of(args[1]);
        Files.createDirectories(output);
        DecompInterface decompiler = new DecompInterface();
        decompiler.openProgram(currentProgram);
        try {
            for (int j = 2; j < args.length; j++) {
                long rva = Long.decode(args[j]);
                Address address = currentProgram.getImageBase().add(rva);
                disassemble(address);
                Function function = getFunctionAt(address);
                if (function == null) function = createFunction(address, null);
                if (function == null) throw new IllegalStateException("No function at " + args[j]);
                var result = decompiler.decompileFunction(function, 60, monitor);
                if (!result.decompileCompleted()) throw new IllegalStateException(result.getErrorMessage());
                Files.writeString(output.resolve(Long.toHexString(rva) + ".c"),
                    "// Native RVA " + args[j] + "; decompiler output, not original source.\n"
                    + result.getDecompiledFunction().getC(), StandardCharsets.UTF_8);
                println("Exported " + args[j]);
            }
        } finally { decompiler.dispose(); }
    }
}
