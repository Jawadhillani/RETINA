"""Fetch only the left-camera PNGs via HTTP ranges. ZIP CRCs checked on extraction."""
import io, subprocess, zipfile, struct, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

def fetch(spec):
    drive, start, count = map(int,spec.split(':'))
    name=f'2011_09_26_drive_{drive:04d}'
    url=f'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{name}/{name}_sync.zip'
    dest=Path('data')/str(drive)
    dest.mkdir(parents=True,exist_ok=True)
    def get(span):
        return subprocess.check_output(['curl','-fsSL','--retry','3','--max-time','180','-r',span,url])
    end=get('-1048576')
    with zipfile.ZipFile(io.BytesIO(end)) as z:
        frames=sorted([f for f in z.infolist() if '/image_02/data/' in f.filename and f.filename.endswith('.png')],key=lambda f:f.filename)
        base=struct.unpack_from('<L',end,end.rfind(b'PK\x05\x06')+16)[0]-z.start_dir
        wanted=frames[start:start+count]
        print(drive,len(frames),len(wanted),flush=True)
        for f in wanted:f.header_offset+=base
        pending=sorted([f for f in wanted if not (dest/Path(f.filename).name).exists()],key=lambda f:f.header_offset)
        while pending:
            offset=pending[0].header_offset
            group=[]
            while pending and pending[0].header_offset-offset<20000000:group.append(pending.pop(0))
            last=group[-1]
            data=get(f'{offset}-{last.header_offset+last.compress_size+512}')
            for f in group:
                i=f.header_offset-offset
                assert data[i:i+4]==b'PK\x03\x04'
                j=i+30+sum(struct.unpack_from('<HH',data,i+26))
                buf=data[j:j+f.compress_size]
                if f.compress_type==8:
                    import zlib
                    buf=zlib.decompress(buf,-15)
                assert zipfile.crc32(buf)==f.CRC
                (dest/Path(f.filename).name).write_bytes(buf)
        print('done',drive,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:list(pool.map(fetch,sys.argv[1:]))
