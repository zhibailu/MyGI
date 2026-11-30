"""Read-only process access. No write, injection, execution or input APIs."""
import ctypes as c
from ctypes import wintypes as w

kernel = c.WinDLL('kernel32',use_last_error=True)

def bind(name,result,*args):
    method=getattr(kernel,name)
    method.restype,method.argtypes=result,args
    return method

_open=bind('OpenProcess',w.HANDLE,w.DWORD,w.BOOL,w.DWORD)
_close=bind('CloseHandle',w.BOOL,w.HANDLE)
_read=bind('ReadProcessMemory',w.BOOL,w.HANDLE,c.c_void_p,c.c_void_p,c.c_size_t,c.POINTER(c.c_size_t))
_query=bind('QueryFullProcessImageNameW',w.BOOL,w.HANDLE,w.DWORD,w.LPWSTR,c.POINTER(w.DWORD))

class ModuleEntry(c.Structure):
    _fields_=[('size',w.DWORD),('module_id',w.DWORD),('pid',w.DWORD),
              ('global_uses',w.DWORD),('process_uses',w.DWORD),('base',c.c_void_p),
              ('bytes',w.DWORD),('module',w.HMODULE),('name',w.WCHAR*256),('path',w.WCHAR*260)]

_snapshot=bind('CreateToolhelp32Snapshot',w.HANDLE,w.DWORD,w.DWORD)
_first=bind('Module32FirstW',w.BOOL,w.HANDLE,c.POINTER(ModuleEntry))
_next=bind('Module32NextW',w.BOOL,w.HANDLE,c.POINTER(ModuleEntry))


def module_base(pid,executable):
    handle=_snapshot(0x18,pid) # TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32
    if handle == c.c_void_p(-1).value:
        raise c.WinError(c.get_last_error())
    try:
        entry=ModuleEntry();entry.size=c.sizeof(entry)
        more=_first(handle,c.byref(entry))
        while more:
            if entry.path.casefold() == executable.casefold(): return entry.base
            more=_next(handle,c.byref(entry))
        raise RuntimeError('Game executable module was not found')
    finally: _close(handle)


class ReadOnlyProcess:
    def __init__(self,pid):
        self.handle=_open(0x1010,False,pid) # QUERY_LIMITED_INFORMATION | VM_READ
        if not self.handle:
            raise c.WinError(c.get_last_error())

    @property
    def executable(self):
        buffer=c.create_unicode_buffer(32768);length=w.DWORD(len(buffer))
        if not _query(self.handle,0,buffer,c.byref(length)):
            raise c.WinError(c.get_last_error())
        return buffer.value

    def read(self,address,size):
        if not 0 < address < 2**47 or not 0 < size <= 1024*1024:
            raise ValueError('Invalid read-only process range')
        buffer=c.create_string_buffer(size);count=c.c_size_t()
        if not _read(self.handle,address,buffer,size,c.byref(count)):
            raise c.WinError(c.get_last_error())
        if count.value != size:
            raise RuntimeError('Partial process read')
        return buffer.raw

    def close(self):
        if self.handle:
            handle,self.handle=self.handle,None
            if not _close(handle):
                raise c.WinError(c.get_last_error())

    def __enter__(self): return self
    def __exit__(self,*args): self.close()


class ObjectBasicInformation(c.Structure):
    _fields_=[('attributes',w.ULONG),('granted_access',w.ULONG),
              ('handle_count',w.ULONG),('pointer_count',w.ULONG),('reserved',w.ULONG*10)]


def granted_access(handle):
    # Report actual handle rights; successful OpenProcess alone does not prove VM_READ.
    dll=c.WinDLL('ntdll')
    query=dll.NtQueryObject
    query.restype=c.c_long
    query.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.ULONG,c.POINTER(w.ULONG)]
    info=ObjectBasicInformation();size=w.ULONG()
    status=query(handle,0,c.byref(info),c.sizeof(info),c.byref(size))
    if status < 0:
        raise RuntimeError(f'NtQueryObject failed: {status & 0xffffffff:#x}')
    return info.granted_access


def probe_module_access():
    from .window import find_game,process_elevated
    import os
    game=find_game()
    # EnumProcessModules requires QUERY_INFORMATION, separate from limited-query access.
    handle=_open(0x410,False,game.pid)
    result=dict(service_elevated=process_elevated(os.getpid()),query_information=bool(handle))
    if not handle:
        result.update(error=str(c.WinError(c.get_last_error())),winerror=c.get_last_error())
        return result
    try:
        result['requested_access']=0x410
        result['granted_access']=granted_access(handle)
        result['vm_read_granted']=bool(result['granted_access'] & 0x10)
        enum=bind('K32EnumProcessModulesEx',w.BOOL,w.HANDLE,c.POINTER(w.HMODULE),w.DWORD,c.POINTER(w.DWORD),w.DWORD)
        modules=(w.HMODULE*1024)();needed=w.DWORD()
        if not enum(handle,modules,c.sizeof(modules),c.byref(needed),3):
            result.update(error=str(c.WinError(c.get_last_error())),winerror=c.get_last_error())
        else:
            result.update(module_count=needed.value//c.sizeof(w.HMODULE))
        # Readability of image bytes is a distinct permission from opening a handle.
        image=c.create_string_buffer(2);count=c.c_size_t()
        # Preferred image address is a permission probe only, never a runtime base.
        address=modules[0] if result.get('module_count') else 0x140000000
        result['memory_read_succeeded']=bool(_read(handle,address,image,2,c.byref(count)))
        result['base_verified']=bool(result.get('module_count'))
        if not result['memory_read_succeeded']: result['read_winerror']=c.get_last_error()
    finally: _close(handle)
    return result


def probe_access():
    # Discovery is read-only; do not construct a GameSession or input owner.
    from mygi.adapters.windows.window import find_game,process_elevated
    game=find_game()
    result=dict(pid=game.pid,elevated=process_elevated(game.pid),handle_opened=False)
    try:
        with ReadOnlyProcess(game.pid) as process:
            result.update(handle_opened=True,executable=process.executable)
    except OSError as error:
        result.update(error=str(error),winerror=error.winerror)
    return result
