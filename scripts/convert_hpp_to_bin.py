#!/usr/bin/env python3

import argparse, os, sys

def isAl_Num(l):
    #           'A'    -    'Z'          'a'    -    'z'           '0'    -    '9'    '_'
    return (l >= 65 and l <= 90) or (l >= 97 and l <= 122) or (l >= 48 and l <= 57) or 95 == l

parser = argparse.ArgumentParser(description="Converts embedded in *.hpo tokenizers into binary form.")
parser.add_argument("-i", "--input-hpp", required=True)
parser.add_argument("-op", "--output-prefix", required=True)
parser.add_argument("-b", "--buffer-size", type=int, default=655360, required=False)
args = parser.parse_args()
BUFSIZE = max(1, args.buffer_size)
ERP = f"\n{sys.argv[0]}: "
IFL = f"\"{args.input_hpp}\""
if not (os.path.exists(args.input_hpp) and os.path.isfile(args.input_hpp)):
    print(f"{ERP}{IFL} is not a file\n")
    quit(1)
if args.input_hpp == args.output_prefix or (os.path.exists(args.output_prefix) and os.path.samefile(args.input_hpp, args.output_prefix)):
    print(f"{ERP}overwriting of input file ({IFL}) is not supported\n")
    quit(2)
try:
    f = open(args.input_hpp, 'rb')
except:
    print(f"{ERP}cannot open {IFL}\n")
    quit(3)
f.seek(0, 2)
s = f.tell()
print(f"parsing {IFL}, {s} bytes")
array_name = ""
array_data = bytearray()
is_array = False
last_token = ""
token = ""
out_name = f"{args.output_prefix}___error"
p = 0
c = 0
is_error = False
is_written = False
a5 = False
need_tail = True
while p < s:
    try:
        f.seek(p, 0)
        b = f.read(BUFSIZE)
    except:
        print(f"{ERP}cannot read {IFL}\n")
        f.close()
        quit(4)
    m = len(b)
    while c < m:
        if a5:
            try:
                array_data += bytes([int(last_token, 16)])
            except:
                is_error = True
                break
            last5 = (m - c) % 5
            t = b[c:(m - last5)].decode("latin-1").split(",")[:-1]
            for n in t:
                if len(n) <= 3:
                    break  # assuming strict "0x00,0x00," array format
                try:
                    array_data += bytes([int(n, 16)])
                    c = c + 5
                except:
                    break  # error, switching to byte-wise parsing
            a5 = False
            last_token = token = ""
            if c >= m:
                continue
        l = b[c]
        if isAl_Num(l):
            token += chr(l)
            if len(last_token):
                if is_array:
                    try:
                        array_data += bytes([int(last_token, 16)])
                    except:
                        is_error = True
                        break
                    last_token = ""
        else:
            if len(token):
                last_token = token
                token = ""
                if is_array:
                    a5 = True  # attempting 5-byte format after 1 successful number
            if 91 == l:  # [
                array_name = last_token
                # array name can be used as suffix:
                #out_name = f"{args.output_prefix}___{array_name}.bin"
                # but then a manual mapping between definition names
                # and decoded files will be needed in CMake,
                # therefore simple 1 header = 1 array = 1 bin is assumed
                out_name = f"{args.output_prefix}"
                last_token = ""
            elif 123 == l:  # {
                if is_written:
                    print(f"{ERP}the header should contain exactly 1 array\n")
                    is_error = True
                    break
                if is_array:
                    print(f"{ERP}array must be 1-dimensional\n")
                    is_error = True
                    break
                is_array = True
                last_token = ""
            elif 125 == l:  # }
                if not len(array_name):
                    print(f"{ERP}array name not found\n")
                    is_error = True
                    break
                if len(last_token):  # can be empty after 5-byte
                    try:
                        array_data += bytes([int(last_token, 16)])
                    except:
                        is_error = True
                        break
                    last_token = ""
                e = p + c + 2
                print("\r%0.2f%%,\t%s\u001b[K" % (e / s * 100, array_name))
                need_tail = abs(e - s) / s >= 0.00005
                try:
                    with open(out_name, "wb") as o:
                        o.write(array_data)
                        is_written = True
                except:
                    print(f"{ERP}error writing \"{out_name}\"\n")
                    f.close()
                    quit(5)
                array_data = bytearray()
                array_name = ""
                is_array = False
                a5 = False
        c += 1
    if is_error:
        break
    p += m
    c = 0
    if need_tail:
        print("\r%0.2f%%" % (p / s * 100), end="\u001b[K")

f.close()
if is_array:
    print(f"{ERP}\"{out_name}\" decoding incomplete, stopped at position {p + c}, last token was: \"{last_token}\"\n")
    quit(6)
elif s == 0:
    print(f"{ERP}{IFL} is empty\n")
    quit(7)
elif is_error:
    print(f"{ERP}interrupted or unsupported syntax in {IFL}.\nNote that comments and digraphs aren't supported.\n")
    quit(8)
elif not is_written:
    print(f"{ERP}no arrays were written\n")
    quit(9)
elif need_tail:
    print()
